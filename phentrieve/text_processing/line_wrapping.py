"""Join hard-wrapped lines, and only those.

Text pasted from PDFs and EHR systems breaks a sentence at a fixed column. A
sentence splitter reads each line break as a sentence end, so "no evidence
of<newline>seizures" loses its negation. Notes also list one finding per line,
and joining those lines lets one finding's negation reach the next. A line
break is therefore replaced only when the text shows that it is a wrap:

- the line ends, or the next one starts, with a word that needs its other half
  ("no evidence of", "or ataxia"); or
- a bulleted line is filled and the next one is indented further; or
- the line is filled: the first word of the next line would not have fitted
  into the width of the block, the line is long, and the block reads as prose.

Everything else (short lines, bullets, headings, "label: value" lines, blank
lines) keeps its line break.
"""

import re

from phentrieve.text_processing.cleaners import same_length_lower
from phentrieve.text_processing.resource_loader import load_language_resource
from phentrieve.utils import load_user_config, normalize_language_code

_NEWLINE = re.compile(r"\r\n|\r|\n")
# "- item", "* item", "-item", "1. item", "2) item", "a) item"
_BULLET = re.compile(
    r"(?:[-*+\u2022\u2023\u25aa\u25cf\u00b7\u2013\u2014]|\w{1,2}[.)](?=\s))\s*"
)
# "Eyes: ...", "Past history (paternal):"
_LABEL = re.compile(r"[^\W\d_][^:.;,\r\n]{0,40}:(?=\s|$)")
_SENTENCE_END = re.compile(r"[^\W\d_]{3}[.!?](?=\s|$)")
# Continuation words that are also abbreviations, or stand at the end of an item.
_UNSURE_END_WORDS = frozenset({"a", "as", "in", "at", "o", "e", "y", "u"})
_GERMAN_PHRASE_END = re.compile(
    r"[a-z\u00e4\u00f6\u00fc\u00df]*(?:bar|ig|isch|lich|iv|al|\u00e4r|ell|los|haft|iert)|"
    r"(?:[a-z\u00e4\u00f6\u00fc\u00df]*ge|be|ver|er|ent|zer)(?!steht|stehen|reits)"
    r"[a-z\u00e4\u00f6\u00fc\u00df]{2,}(?:t|en)|"
    r"beidseits|links|rechts|bds\.?|vorhanden|normal|positiv|negativ"
)
_LINE_FINAL_PUNCTUATION = ".!?:;"
_CLOSERS = "\"')]}\u201d\u00bb"

# A filled line shorter than this can be a list item of the same length.
_MIN_FILLED_LINE_CHARS = 40
# In a block without any sentence punctuation, only longer lines count.
_MIN_FILLED_LINE_CHARS_WITHOUT_PROSE = 60
# Narrow columns: this many filled lines that go on in lower case show the wrap.
_MIN_NARROW_COLUMN_LINES = 3
_MIN_NARROW_LINE_CHARS = 25


def _continuation_words(filename: str, language: str) -> frozenset[str]:
    resources = load_language_resource(
        default_resource_filename=filename,
        config_key_for_custom_file=filename.replace(".json", "_file"),
        language_resources_config_section=load_user_config().get(
            "language_resources", {}
        ),
    )
    return frozenset(resources.get(language, resources.get("en", [])))


def _starts_new_item(line: str) -> bool:
    return bool(_BULLET.match(line) or _LABEL.match(line))


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _starts_lower(line: str) -> bool:
    """True if the line starts like the middle of a sentence."""
    first = line.lstrip("\"'([{")[:1]
    return bool(first) and not first.isupper()


def _is_open_ended_word(words: list[str], following: str, language: str) -> bool:
    """True unless the last word only looks like "a", "as" or "in".

    "Echo: no AS", "hepatitis A" and "IOL in" end an item of a list.
    """
    last = words[-1]
    if last.lower() in _UNSURE_END_WORDS and last.isupper():
        # "He was seen. A<newline>second visit"
        return len(words) > 1 and words[-2][-1] in ".!?"
    if last.isupper() and len(last) > 1 and not " ".join(words).isupper():
        return False
    return not (
        language != "de"
        and last.lower() in _UNSURE_END_WORDS
        and not _starts_lower(following)
    )


def _ends_phrase(word: str) -> bool:
    """True for a German word that no noun follows ("tastbar", "nachgewiesen").

    An adjective in front of its noun is inflected ("deutliche").
    """
    return bool(_GERMAN_PHRASE_END.fullmatch(word))


def _wrapped_breaks(
    lines: list[str],
    language: str,
    end_words: frozenset[str],
    start_words: frozenset[str],
) -> list[bool]:
    """For each line but the last: is the break after it a wrap?"""
    width = max(len(line.rstrip()) for line in lines)
    texts = [line.strip() for line in lines]
    prose = any(_SENTENCE_END.search(text) for text in texts)

    open_ended = []  # the break can be a wrap at all
    filled = []  # the next word would not have fitted into this line
    for line, text, following in zip(lines, texts, texts[1:], strict=False):
        open_ended.append(
            text.rstrip(_CLOSERS)[-1:] not in _LINE_FINAL_PUNCTUATION
            and not _starts_new_item(following)
        )
        first_word = following.split(maxsplit=1)[0]
        filled.append(len(line.rstrip()) + 1 + len(first_word) > width)

    flowing = [
        is_open and is_filled and _starts_lower(following)
        for is_open, is_filled, following in zip(
            open_ended, filled, texts[1:], strict=True
        )
    ]
    min_chars = _MIN_FILLED_LINE_CHARS
    if not prose:
        min_chars = _MIN_FILLED_LINE_CHARS_WITHOUT_PROSE
    elif sum(flowing) >= max(_MIN_NARROW_COLUMN_LINES, 0.75 * sum(open_ended)):
        min_chars = _MIN_NARROW_LINE_CHARS

    breaks = []
    for i, (text, following) in enumerate(zip(texts, texts[1:], strict=False)):
        if not open_ended[i]:
            breaks.append(False)
            continue
        words = same_length_lower(text).split()
        if len(words) == 1 and i and breaks[i - 1]:
            # "with<newline>no<newline>tremor": the line goes on from the one before.
            words = same_length_lower(texts[i - 1]).split()[-1:] + words
        next_word = following.split(maxsplit=1)[0]
        if (
            (
                words[-1].lstrip("\"'([{") in end_words
                or " ".join(words[-2:]) in end_words
            )
            and _is_open_ended_word(text.split(), following, language)
        ) or next_word in start_words:
            breaks.append(True)
            continue
        # Without such a word, a line in capitals is a heading or a list item.
        if text.isupper():
            breaks.append(False)
        elif (
            filled[i]
            and len(lines[i].rstrip()) >= _MIN_FILLED_LINE_CHARS
            and _BULLET.match(text)
            and _indent(lines[i + 1]) > _indent(lines[i])
            and _starts_lower(following)
        ):
            breaks.append(True)
        elif not filled[i] or len(lines[i].rstrip()) < min_chars:
            breaks.append(False)
        elif _starts_lower(following):
            # Without any punctuation the lines can be the items of a list.
            breaks.append(prose)
        else:
            # German nouns: a list capitalises every line, wrapped prose goes on
            # in lower case somewhere or breaks after a lower-case word.
            last_word = text.split()[-1]
            breaks.append(
                language == "de"
                and prose
                and (any(flowing) or last_word.islower())
                and not _ends_phrase(last_word)
            )
    return breaks


def join_wrapped_lines(text: str, language: str) -> str:
    """Replace the line breaks inside hard-wrapped sentences by spaces.

    Only line-break characters change, each into one space, so every offset
    into the result is an offset into ``text``.
    """
    newlines = list(_NEWLINE.finditer(text))
    if not newlines:
        return text
    language = normalize_language_code(language)
    end_words = _continuation_words("line_end_continuation_words.json", language)
    start_words = _continuation_words("line_start_continuation_words.json", language)

    starts = [0, *(match.end() for match in newlines)]
    ends = [*(match.start() for match in newlines), len(text)]
    lines = [text[s:e] for s, e in zip(starts, ends, strict=True)]

    parts: list[str] = []
    copied_until = 0
    block_start = 0
    while block_start < len(lines):
        if not lines[block_start].strip():
            block_start += 1
            continue
        block_end = block_start
        while block_end < len(lines) and lines[block_end].strip():
            block_end += 1
        if block_end - block_start > 1:
            wrapped = _wrapped_breaks(
                lines[block_start:block_end], language, end_words, start_words
            )
            for offset, is_wrap in enumerate(wrapped):
                if is_wrap:
                    newline = newlines[block_start + offset]
                    parts.append(text[copied_until : newline.start()])
                    parts.append(" " * (newline.end() - newline.start()))
                    copied_until = newline.end()
        block_start = block_end
    parts.append(text[copied_until:])
    return "".join(parts)

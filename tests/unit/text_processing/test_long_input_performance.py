"""Long notes and degenerate input must not take quadratic time."""

import re
import time

import pytest

from phentrieve.text_processing import chunkers
from phentrieve.text_processing.chunkers import (
    ConjunctionChunker,
    FineGrainedPunctuationChunker,
    SentenceChunker,
)
from phentrieve.text_processing.cleaners import (
    clean_internal_newlines_and_extra_spaces,
)
from phentrieve.text_processing.pipeline import TextProcessingPipeline

pytestmark = pytest.mark.unit

_N = 30_000


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(
            lambda: ConjunctionChunker("en").chunk(["a" + " " * _N + "b"]),
            id="conjunction-spaces",
        ),
        pytest.param(
            lambda: clean_internal_newlines_and_extra_spaces("a" + " " * _N + "b"),
            id="cleaner-spaces",
        ),
        pytest.param(
            lambda: FineGrainedPunctuationChunker("en").chunk(["1" * _N]),
            id="decimal-digits",
        ),
        pytest.param(
            lambda: FineGrainedPunctuationChunker("en").chunk(["3.5, " * (_N // 5)]),
            id="many-decimals",
        ),
    ],
)
def test_degenerate_runs_stay_fast(run) -> None:
    # Quadratic versions need 3-20 s here, linear ones a few milliseconds.
    started = time.perf_counter()
    run()
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("fever \n and\n\n  rash\tnow", "fever and rash\tnow"),
        ("\n a  b \n", "a b"),
    ],
)
def test_whitespace_cleaning_is_unchanged(text, expected) -> None:
    assert clean_internal_newlines_and_extra_spaces(text) == expected


def test_conjunction_and_decimal_splits_are_unchanged() -> None:
    assert ConjunctionChunker("en").chunk(["fever  \n and   rash or cough"]) == [
        "fever",
        "and   rash",
        "or cough",
    ]
    assert FineGrainedPunctuationChunker("en").chunk(
        ["TSH 12.5, Dr. Lee: 38,5 C and 1.2.3; __ABBR9__."]
    ) == ["TSH 12.5", "Dr. Lee", "38,5 C and 1.2.3", "__ABBR9__."]


_SENTENCES = [
    "The patient no. {i} has no fever, ataxia or cough.",
    "At {i}.5 months severe hypotonia was noted by Dr. Lee.",
    "His mother has scoliosis since 19{i:02d}.",
    "Is there any e.g. visual impairment? It was not reported.",
]


def _paragraph(chars: int, separator: str = " ") -> str:
    parts: list[str] = []
    while sum(map(len, parts)) < chars:
        i = len(parts)
        parts.append(_SENTENCES[i % 4].format(i=i % 100))
    return separator.join(parts)


def test_long_paragraph_gives_the_same_sentences_in_parts(monkeypatch) -> None:
    text = _paragraph(12_000)
    whole = SentenceChunker("en")._segment_into_sentences(text, "en")
    sizes: list[int] = []
    segment = SentenceChunker._segment_into_sentences

    def spy(self, part, lang="en"):
        sizes.append(len(part))
        return segment(self, part, lang)

    monkeypatch.setattr(SentenceChunker, "_segment_into_sentences", spy)

    assert SentenceChunker("en").chunk([text]) == whole
    assert len(sizes) > 1
    assert max(sizes) < 5_500


@pytest.mark.parametrize(
    "text", [_paragraph(12_000), _paragraph(12_000, "\n"), "a" * 9000]
)
def test_long_segment_parts_add_up_to_the_text(text) -> None:
    assert "".join(chunkers._split_long_segment(text)) == text


def test_long_segment_is_not_cut_at_an_abbreviation() -> None:
    filler = "x" * chunkers._MAX_SENTENCE_SPLITTER_CHARS
    text = f"{filler} seen by Dr. Smith approx. Ten days ago. Then ataxia was noted."

    parts = chunkers._split_long_segment(text)

    # "approx." is a lowercase word of six letters: a splitter may cut there too,
    # but titles and short abbreviations stay whole.
    assert not any(re.search(r"\bDr\.\s*$", part) for part in parts)
    assert "".join(parts) == text


@pytest.mark.parametrize(
    ("text", "limit"),
    [("sa m\u00e8re rapporte, " * 2000, 12.0), ("aucune,ataxie," * 3000, 4.0)],
    ids=["relatives", "no-spaces"],
)
def test_note_without_sentence_end_stays_fast(text, limit) -> None:
    # French has no spaCy model here, whose own time would hide the rules.
    pipeline = TextProcessingPipeline("fr", [{"type": "fine_grained_punctuation"}], {})
    pipeline.process("toux")
    started = time.process_time()
    pipeline.process(text)
    # Quadratic versions need 25 s and 6 s here, this one less than 1 s. CPU time and
    # the limits leave room for CI, where coverage and parallel tests took 4.2 s.
    assert time.process_time() - started < limit

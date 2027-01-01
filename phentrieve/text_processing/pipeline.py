"""
Text processing pipeline orchestrator for Phentrieve.

This module provides pipeline components that manage the sequence
of text processing operations including chunking and assertion detection.
"""

import logging
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from itertools import islice
from typing import Any

from sentence_transformers import SentenceTransformer

from phentrieve.text_processing.assertion_detection import (
    RELATIVE_CLAUSE,
    AssertionDetector,
    AssertionStatus,
    CombinedAssertionDetector,
    _iter_cue_spans,
    _same_length_lower,
    closed_list_end,
    get_spacy_model,
    goes_on_with_or,
    is_determiner_negation,
    load_context_cues,
    load_single_object_cues,
    opens_clause,
    pseudo_cue_spans,
    subject_exclusions,
    unmatched_closing_bracket,
)
from phentrieve.text_processing.chunkers import (
    _FINE_GRAINED_ABBR_PATTERN,
    _FINE_GRAINED_DECIMAL_PATTERN,
    NoOpChunker,
    TextChunker,
)
from phentrieve.text_processing.cleaners import (
    RejoinedText,
    clean_internal_newlines_and_extra_spaces,
    normalize_line_endings,
    rejoin_line_break_hyphens,
)
from phentrieve.text_processing.family_context import (
    HISTORY_CUES,
    FamilyRole,
    classify_family_cue,
    is_empty_history,
    mentions_patient,
    opens_with_person,
)
from phentrieve.text_processing.form_answers import (
    FormAnswer,
    find_form_answers,
    find_heading_items,
)
from phentrieve.text_processing.line_wrapping import join_wrapped_lines
from phentrieve.text_processing.negation_scope import (
    find_new_item,
    has_plural_verb,
    opens_with_hedge,
)
from phentrieve.text_processing.normality_scope import (
    load_normality_cues,
    split_normality_contrast,
)
from phentrieve.text_processing.spans import find_span_in_text
from phentrieve.utils import normalize_language_code
from phentrieve.utils import sanitize_log_value as _sanitize

logger = logging.getLogger(__name__)

_SENTENCE_BREAKS = (".", "!", "?", ";", "\n")
_SENTENCE_BREAK_PATTERN = re.compile(r"[.!?;\n]")
# "- No seizures", "-No seizures"
_LEADING_BULLET = " \t\r-*+\u2022\u2013\u2014"
_SUBJECT_DEPS = ("nsubj", "nsubjpass", "nsubj:pass", "sb")
FAMILY_EXPERIENCER = "family_history"
# Text on each side of a relative that shows its role in the sentence.
_FAMILY_WINDOW_CHARS = 300
# So many relatives of a sentence are looked at per chunk; keeps a long note
# without any sentence end from taking quadratic time.
_MAX_FAMILY_CUES = 30
# A relative who reports, not has, the finding (en/de/fr/es/nl verb lemmas).
_REPORTING_LEMMAS = frozenset(
    {
        "report", "notice", "describe", "state", "mention", "observe", "say",
        "tell", "berichten", "bemerken", "schildern", "beschreiben",
        "angeben", "erzählen", "beobachten", "rapporter", "signaler",
        "décrire", "remarquer", "observer", "raconter", "referir", "informar",
        "describir", "notar", "observar", "relatar", "contar", "melden",
        "vertellen", "beschrijven", "opmerken", "merken", "zeggen",
    }
)  # fmt: skip
# Heads that mark the relative as the source: "according to", "laut", "nach Angaben".
_SOURCE_LEMMAS = frozenset(
    {"accord", "according", "laut", "angabe", "selon", "según", "volgens"}
)
# "or" goes on with a negated list even if a verb follows it.
_LIST_CONTINUATION = re.compile(r"\W*(?:or|nor|oder|noch|ou|ni|o|u|of)\b")


def _is_infinitive(token: Any) -> bool:
    """An infinitive complement ("reported to have X"): the subject has X."""
    return token.dep_ == "xcomp" or (
        token.dep_ in ("ccomp", "oc")
        and any(
            child.dep_ in ("aux", "pm") and child.lower_ in ("to", "zu")
            for child in token.subtree
        )
    )


def _is_relative_pronoun(token: Any) -> bool:
    """True if ``token`` is a relative pronoun introducing a relative clause."""
    return "Rel" in token.morph.get("PronType") or (
        token.tag_ in ("WP", "WDT", "PRELS")
        and token.head.dep_ in ("relcl", "rc", "acl:relcl")
    )


def _mask_non_sentence_periods(text: str) -> str:
    """Replace periods inside abbreviations and decimals with spaces (same length)."""
    text = _FINE_GRAINED_ABBR_PATTERN.sub(lambda m: m.group(0).replace(".", " "), text)
    return _FINE_GRAINED_DECIMAL_PATTERN.sub(
        lambda m: m.group(0).replace(".", " "), text
    )


class _SentenceContext:
    """Cue and parse lookups over the sentences of one document (#400)."""

    def __init__(self, text: str, language: str, pseudo_spans: list[tuple[int, int]]):
        self.text = text
        self._break_text = _mask_non_sentence_periods(text)
        self.lower = _same_length_lower(text)
        # "not only" / "cannot be ruled out" hold no usable cue
        for start, end in pseudo_spans:
            self.lower = self.lower[:start] + " " * (end - start) + self.lower[end:]
        self.language = language
        self.nlp = get_spacy_model(language)
        self.forward_negation = load_context_cues(
            language, "NEGATED_EXISTENCE", "FORWARD"
        )
        self.backward_negation = load_context_cues(
            language, "NEGATED_EXISTENCE", "BACKWARD"
        )
        self.single_object_negation = load_single_object_cues(language)
        self.terminate = load_context_cues(language, "TERMINATE")
        self.family = load_context_cues(language, "FAMILY")
        self._docs: dict[int, Any] = {}
        # Looked up by bisection: a note can be one sentence of thousands of chunks.
        self._breaks = [
            m.start() for m in _SENTENCE_BREAK_PATTERN.finditer(self._break_text)
        ]
        self._cue_spans: dict[tuple[str, ...], list[tuple[int, int]]] = {}

    def sentence_start(self, pos: int) -> int:
        index = bisect_left(self._breaks, pos)
        return self._breaks[index - 1] + 1 if index else 0

    def _sentence_end(self, pos: int) -> int:
        """End of the sentence with its punctuation, which the parser relies on."""
        index = bisect_left(self._breaks, pos)
        return self._breaks[index] + 1 if index < len(self._breaks) else len(self.text)

    def prefetch_sentences(
        self, chunks: list[dict[str, Any]], spans: list[tuple[int, int]]
    ) -> None:
        """Batch-parse only the unique candidate sentences needed by post-passes."""
        if self.nlp is None:
            return

        candidate_starts: set[int] = set()

        # Candidate sentences for _propagate_list_negation
        active_neg_sent_start: int | None = None
        for idx, (chunk, (start, end)) in enumerate(zip(chunks, spans, strict=True)):
            if start < 0:
                active_neg_sent_start = None
                continue
            sent_start = self.sentence_start(start)
            status = chunk["status"]
            if status is AssertionStatus.NEGATED:
                if self.last_cue(self.forward_negation, sent_start, end):
                    active_neg_sent_start = sent_start
                else:
                    active_neg_sent_start = None
            elif (
                status is AssertionStatus.AFFIRMED
                and active_neg_sent_start == sent_start
                and idx > 0
                and spans[idx - 1][1] <= start
                and not any(
                    t in self._break_text[spans[idx - 1][1] : start]
                    for t in _SENTENCE_BREAKS
                )
            ):
                candidate_starts.add(sent_start)
                candidate_starts.add(self.sentence_start(spans[idx - 1][1]))
            else:
                active_neg_sent_start = None

        # Candidate sentences for _mark_family_experiencer
        if self.family:
            for start, end in spans:
                if start < 0:
                    continue
                sent_start = self.sentence_start(start)
                if cue_span := self.last_cue(self.family, sent_start, end):
                    cue_start, cue_end = cue_span
                    candidate_starts.add(self.sentence_start(cue_start))
                    candidate_starts.add(self.sentence_start(cue_end))

        to_parse = sorted(s for s in candidate_starts if s not in self._docs)
        if len(to_parse) >= 2:
            texts = [self.text[s : self._sentence_end(s)] for s in to_parse]
            for s, doc in zip(
                to_parse, self.nlp.pipe(texts, batch_size=64), strict=True
            ):
                self._docs[s] = doc

    def cues_backwards(
        self, cues: tuple[str, ...], start: int, end: int
    ) -> Iterator[tuple[int, int]]:
        """Word-bounded matches of the cues inside [start, end), last one first."""
        if cues not in self._cue_spans:
            self._cue_spans[cues] = sorted(
                {span for cue in cues for span in _iter_cue_spans(self.lower, cue)}
            )
        spans = self._cue_spans[cues]
        for index in range(bisect_left(spans, (end, 0)) - 1, -1, -1):
            if spans[index][0] < start:
                return
            if spans[index][1] <= end:
                yield spans[index]

    def last_cue(
        self, cues: tuple[str, ...], start: int, end: int
    ) -> tuple[int, int] | None:
        return next(self.cues_backwards(cues, start, end), None)

    def tokens(self, start: int, end: int) -> list[Any]:
        """Parsed tokens in [start, end); the whole sentence is parsed for context."""
        if self.nlp is None:
            return []
        sent_start = self.sentence_start(start)
        if sent_start not in self._docs:
            sent_end = self._sentence_end(start)
            self._docs[sent_start] = self.nlp(self.text[sent_start:sent_end])
        doc = self._docs[sent_start]
        first = bisect_left(doc, start - sent_start, key=lambda t: t.idx)
        last = bisect_left(doc, end - sent_start, key=lambda t: t.idx)
        return [t for t in doc[first:last] if not t.is_space]

    def _cue_text(self, cue_span: tuple[int, int]) -> str:
        return " ".join(self.lower[slice(*cue_span)].split())

    def closes_list(self, cue_span: tuple[int, int], end: int) -> bool:
        """True if nothing after ``end`` can belong to what the cue negates.

        "cannot walk", "nie Krampfanfaelle" take one object, and "neither A nor
        B" is complete.
        """
        cue = self._cue_text(cue_span)
        if cue in self.single_object_negation:
            # "nie eine Ataxie, einen Tremor oder eine Spastik" is a list after all.
            return cue == "cannot" or not goes_on_with_or(
                self.lower, end, self._sentence_end(end), self.language
            )
        # The "nicht" of "Ptosis nicht vorhanden" negates what stands before it.
        if any(
            start <= cue_span[0] and cue_span[1] <= stop
            for start, stop in self.cues_backwards(
                self.backward_negation,
                self.sentence_start(cue_span[0]),
                self._sentence_end(cue_span[0]),
            )
        ):
            return True
        # One character more: the comma that ends the list stands behind ``end``.
        return (
            0
            < closed_list_end(self.lower, cue, cue_span[1], end + 1, self.language)
            <= end
        )

    def opens_new_item(
        self, cue_span: tuple[int, int] | None, start: int, end: int
    ) -> bool:
        """True if [start, end) holds "and possible B" or, after "no", "and a B"."""
        determiner = cue_span is not None and is_determiner_negation(
            self._cue_text(cue_span)
        )
        return (
            find_new_item(
                self.lower, start, end, self.language, with_article=determiner
            )
            is not None
        )

    def opens_clause(self, start: int, end: int) -> bool:
        """True if [start, end) holds a new clause: a finite verb or a subject."""
        if self.nlp is None:
            return opens_clause(self.lower, start, end, self.language)
        return any(
            "Fin" in t.morph.get("VerbForm") or t.dep_ in _SUBJECT_DEPS
            for t in self.tokens(start, end)
        )

    def has_new_subject(self, start: int, end: int, *, skip_first_verb: bool) -> bool:
        """True if a subject other than a relative pronoun stands in [start, end).

        ``skip_first_verb`` leaves out the object of "Ein Onkel hatte Epilepsie",
        which the parser may take for the subject of that verb. Without any verb,
        "Brother with ataxia, sister healthy" has no subject there either.
        """
        tokens = self.tokens(start, end)
        verb = None
        if skip_first_verb:
            verb = next((t.i for t in tokens if t.pos_ in ("VERB", "AUX")), None)
            if verb is None:
                return False
        return any(
            t.dep_ in _SUBJECT_DEPS and not _is_relative_pronoun(t) and t.head.i != verb
            for t in tokens
        )

    def is_informant(self, start: int, end: int) -> bool:
        """True if the relative in [start, end) only reports the finding.

        "Mother reports seizures" / "Laut Mutter Krampfanfaelle" describe the
        patient: the relative is the subject of a reporting verb or the source
        of "according to" / "laut" / "nach Angaben".
        """
        if self.lower[start:end] in HISTORY_CUES:
            return False  # "Family history reports ..." is no person
        if self.nlp is None:
            # shortcut: without spaCy, inflected reporting verbs are not detected; install the language's spaCy model to enable
            return (
                self.last_cue(
                    tuple(sorted(_SOURCE_LEMMAS)), self.sentence_start(start), start
                )
                is not None
            )
        for token in self.tokens(start, end):
            head = token.head
            # German separable verbs: "gibt ... an" -> "angeben".
            particles = "".join(c.lemma_ for c in head.children if c.dep_ == "svp")
            # Active subjects only: "the brother was observed with ..." is his,
            # as is "Father reported to have epilepsy" (xcomp).
            if (
                token.dep_ in ("nsubj", "sb")
                and (particles + head.lemma_).lower() in _REPORTING_LEMMAS
                and not any(_is_infinitive(c) for c in head.children)
            ):
                return True
            if any(
                ancestor.lemma_.lower() in _SOURCE_LEMMAS
                for ancestor in list(token.ancestors)[:2]
            ):
                return True
        return False


def _completes_verb(verb: Any, tokens: list[Any]) -> bool:
    """True if the tokens hold the object of the verb: "does not have" | "ataxia".

    The parser takes "hearing loss" and "feeding difficulties" for verb phrases, so
    a dependent clause of the verb, or the verb as their auxiliary, counts as well.
    """
    return any(
        (
            t.head == verb
            and t.dep_ in ("dobj", "obj", "oa", "xcomp", "acomp", "advmod", "npadvmod")
        )
        or (verb.head == t and verb.dep_ == "aux")
        for t in tokens
    )


def _propagate_list_negation(
    context: _SentenceContext,
    chunks: list[dict[str, Any]],
    spans: list[tuple[int, int]],
) -> None:
    """Carry a forward negation cue over the coordinated list it introduces.

    Chunking splits "No A, B or C" into "A" | "B" | "C", and only the chunk next
    to the cue saw it (#400). A chunk inherits the negation of the chunk before
    it when both are in the same sentence and the text between holds no scope
    terminator (but, however, ...) and no new clause.
    """
    # shortcut: without spaCy, only common finite verbs show a new clause and verb-ending chunks are not detected; install the language's spaCy model to enable
    for idx in range(1, len(chunks)):
        prev, chunk = chunks[idx - 1], chunks[idx]
        (prev_start, prev_end), (start, end) = spans[idx - 1], spans[idx]
        if (
            prev["status"] is not AssertionStatus.NEGATED
            or chunk["status"] is not AssertionStatus.AFFIRMED
            or prev_start < 0
            or start < prev_end
        ):
            continue
        # Only a cue of the sentence that the chunk belongs to can reach it.
        sentence_start = context.sentence_start(start)
        cue_span = context.last_cue(context.forward_negation, sentence_start, prev_end)
        if cue_span and context.closes_list(cue_span, prev_end):
            continue
        if not prev["assertion_details"].get("propagated_negation"):
            # The cue must open a list: a forward cue, and the chunk must end
            # in its object ("Seizures were not observed, ataxia" does not).
            prev_tokens = [
                t for t in context.tokens(prev_start, prev_end) if not t.is_punct
            ]
            if (
                cue_span is None
                or context.last_cue(context.terminate, cue_span[1], prev_end)
                or (
                    prev_tokens
                    and prev_tokens[-1].pos_ in ("VERB", "AUX")
                    and not (
                        context.lower[prev_end:start].isspace()
                        and _completes_verb(prev_tokens[-1], context.tokens(start, end))
                    )
                )
            ):
                continue
        if (
            # A chunk can include its period, so the next sentence may start at its end.
            sentence_start >= prev_end
            or unmatched_closing_bracket(context.lower[prev_end:start]) >= 0
            or context.last_cue(context.terminate, prev_end, end)
            or context.opens_new_item(cue_span, prev_end, end)
            or (
                not _LIST_CONTINUATION.match(context.lower, prev_end)
                and context.opens_clause(prev_end, end)
            )
        ):
            continue
        details = prev["assertion_details"]
        if scopes := details.get("negated_scope_texts"):
            # The cue reaches this chunk too: "sleep" in "denies sleep, appetite or
            # behavior problems" is not the whole of what is negated.
            reached = f"{scopes[-1]}{context.lower[prev_end:end]}"
            prev["assertion_details"] = {
                **details,
                "negated_scope_texts": [*scopes[:-1], " ".join(reached.split())],
            }
        chunk["status"] = AssertionStatus.NEGATED
        chunk["assertion_details"] = {
            **chunk["assertion_details"],
            "final_status": AssertionStatus.NEGATED.value,
            # The whole chunk is in scope, so the chunk-level status applies.
            "negated_scope_texts": [],
            "propagated_negation": True,
        }


def _exclude_coordinated_subjects(
    context: _SentenceContext,
    chunks: list[dict[str, Any]],
    spans: list[tuple[int, int]],
) -> None:
    """Exclude every item of "A, B and C were not observed", not only the last.

    The list has to open the sentence and the verb to be plural; otherwise "A" can
    be a finding of its own.
    """
    subjects = [
        (start, end)
        for start, end, cue_end in subject_exclusions(context.lower, context.language)
        if has_plural_verb(context.lower[end:cue_end], context.language)
        and not context.lower[context.sentence_start(end) : start].strip()
    ]
    starts = [start for start, _ in subjects]
    for chunk, (chunk_start, chunk_end) in zip(chunks, spans, strict=True):
        index = bisect_right(starts, chunk_start) - 1
        if (
            index >= 0
            and chunk_end <= subjects[index][1]
            and chunk["status"] is AssertionStatus.AFFIRMED
        ):
            chunk["status"] = AssertionStatus.NEGATED
            chunk["assertion_details"] = {
                **chunk["assertion_details"],
                "final_status": AssertionStatus.NEGATED.value,
                "negated_scope_texts": [],
            }


def _is_about_relative(context: _SentenceContext, start: int, end: int) -> bool:
    """True if a relative, not the patient, has what the chunk [start, end) says.

    The nearest relative that is no bystander ("child of healthy parents")
    decides, unless a scope terminator, the patient or another subject stands
    between it and the end of the chunk.
    """
    sentence_start = context.sentence_start(start)
    for cue_start, cue_end in islice(
        context.cues_backwards(context.family, sentence_start, end), _MAX_FAMILY_CUES
    ):
        if context.last_cue(context.terminate, cue_end, end):
            return False
        window_start = max(sentence_start, cue_start - _FAMILY_WINDOW_CHARS)
        role = classify_family_cue(
            context.lower[window_start : min(end, cue_end + _FAMILY_WINDOW_CHARS)],
            cue_start - window_start,
            cue_end - window_start,
            context.language,
            context.family,
        )
        if role is FamilyRole.BYSTANDER or context.is_informant(cue_start, cue_end):
            continue
        if role is FamilyRole.LOCATIVE:
            if cue_end > start and not mentions_patient(
                context.lower[cue_end:end], context.language
            ):
                return True
            continue
        # The parser takes the entry of "Mother: epilepsy" for a subject.
        is_label = context.lower.startswith(":", cue_end)
        return not (
            mentions_patient(context.lower[cue_end:end], context.language)
            or not is_label
            and context.has_new_subject(
                cue_end, end, skip_first_verb=role is FamilyRole.ATTACHED
            )
        )
    return False


def _mark_family_experiencer(
    context: _SentenceContext,
    chunks: list[dict[str, Any]],
    spans: list[tuple[int, int]],
) -> None:
    """Mark chunks about a relative ("His brother has scoliosis", #400).

    A family cue from the bundled ConText rules counts for the rest of its
    sentence (see _is_about_relative).
    shortcut: other people (donor, neighbour) are not detected; extend the rules
    if that matters.
    """
    if not context.family:
        return
    for chunk, (start, end) in zip(chunks, spans, strict=True):
        if start >= 0 and _is_about_relative(context, start, end):
            chunk["assertion_details"] = {
                **chunk["assertion_details"],
                "experiencer": FAMILY_EXPERIENCER,
            }


def _apply_headings(
    document_text: str,
    context: _SentenceContext,
    chunks: list[dict[str, Any]],
    spans: list[tuple[int, int]],
) -> None:
    """Carry "Family history:" and "Negative for:" to the lines listed below."""

    def ends_list(item: str) -> bool:
        return (
            is_empty_history(item, context.language)
            or mentions_patient(item, context.language)
            or opens_with_hedge(item, context.language)
        )

    items = list(
        find_heading_items(
            document_text, context.language, tuple(HISTORY_CUES), ends_list
        )
    )
    starts = [start for start, _, _ in items]
    for chunk, (start, end) in zip(chunks, spans, strict=True):
        index = bisect_right(starts, start) - 1
        if start < 0 or index < 0 or end > items[index][1]:
            continue
        details = chunk["assertion_details"]
        if items[index][2]:
            chunk["assertion_details"] = {**details, "experiencer": FAMILY_EXPERIENCER}
        elif chunk["status"] is AssertionStatus.AFFIRMED:
            chunk["status"] = AssertionStatus.NEGATED
            chunk["assertion_details"] = {
                **details,
                "final_status": AssertionStatus.NEGATED.value,
                "negated_scope_texts": [],
            }


def _mask_negative_answers(text: str, answers: list[FormAnswer]) -> str:
    """Blank out the "no" of "Seizures: no", so that it negates only its label."""
    parts = []
    copied_until = 0
    for answer in answers:
        parts.append(text[copied_until : answer.answer_start])
        parts.append(re.sub(r"\w", " ", text[answer.answer_start : answer.answer_end]))
        copied_until = answer.answer_end
    parts.append(text[copied_until:])
    return "".join(parts)


def _apply_form_answers(
    chunks: list[dict[str, Any]],
    spans: list[tuple[int, int]],
    document_text: str,
    answers: list[FormAnswer],
) -> None:
    """Negate the chunks that hold the label of a negative form answer."""
    starts = [answer.label_start for answer in answers]
    for chunk, (start, end) in zip(chunks, spans, strict=True):
        if start < 0:
            continue
        labels = [
            document_text[answer.label_start : answer.label_end].lower()
            for answer in answers[
                max(bisect_right(starts, start) - 1, 0) : bisect_left(starts, end)
            ]
            if answer.answer_end > start
        ]
        if not labels:
            continue
        details = chunk["assertion_details"]
        chunk["status"] = AssertionStatus.NEGATED
        chunk["assertion_details"] = {
            **details,
            "final_status": AssertionStatus.NEGATED.value,
            "negated_scope_texts": [*details.get("negated_scope_texts", []), *labels],
        }


def _postposed_negations(text: str, language: str) -> list[int]:
    """Where cues such as "was ruled out", which negate what precedes, start."""
    lowered = _same_length_lower(text)
    pseudo_spans = pseudo_cue_spans(text, language)
    return [
        start
        for cue in load_context_cues(language, "NEGATED_EXISTENCE", "BACKWARD")
        for start, end in _iter_cue_spans(lowered, cue)
        if not any(s < end and start < e for s, e in pseudo_spans)
    ]


def _split_where_reading_changes(chunk: str, language: str) -> list[str]:
    """Split a chunk that says one thing up to a comma and another behind it.

    A chunk has one status and one experiencer. "Neither fever nor cough, severe
    fatigue", "Fever: no, cough: yes" and "Mother with epilepsy, patient with
    ataxia" hold two; most chunkers split them anyway. Every part is a substring
    of ``chunk``, in order.
    """
    if not re.search(r"[,;]\s", chunk):
        return [chunk]
    lowered = _same_length_lower(chunk)
    cuts: set[int] = set()
    pseudo_spans = pseudo_cue_spans(chunk, language)
    for cue in load_context_cues(language, "NEGATED_EXISTENCE", "FORWARD", paired=True):
        for start, end in _iter_cue_spans(lowered, cue):
            if not any(s < end and start < e for s, e in pseudo_spans):
                cuts.add(closed_list_end(lowered, cue, end, len(chunk), language))
                if remark := RELATIVE_CLAUSE.search(lowered, end):
                    cuts.add(remark.start())
    for answer in find_form_answers(chunk, language):
        cuts.add(answer.answer_end)
        cuts.add(len(chunk[: answer.label_start].rstrip()) - 1)
    relatives = load_context_cues(language, "FAMILY")
    for mark in re.finditer(r"[,;](?=\s)", chunk):
        before = lowered[: mark.start()]
        if opens_with_person(lowered[mark.end() :], language, relatives) and any(
            next(_iter_cue_spans(before, relative), None) for relative in relatives
        ):
            cuts.add(mark.start())
    parts = []
    start = 0
    for cut in sorted(c for c in cuts if 0 < c < len(chunk) and chunk[c] in ",;"):
        parts.append(chunk[start:cut])
        start = cut + 1
    parts.append(chunk[start:])
    return [part.strip() for part in parts if re.search(r"\w", part)]


def _splits_pseudo_cue(
    chunk_span: tuple[int, int], pseudo_spans: list[tuple[int, int]]
) -> bool:
    """True if the chunk holds only part of a phrase like "cannot be ruled out".

    The detector cannot see such a phrase across chunks, so each half reads as
    negated. A chunk holding the whole phrase was already judged correctly.
    """
    chunk_start, chunk_end = chunk_span
    return any(
        chunk_start < pseudo_end
        and chunk_end > pseudo_start
        and not (chunk_start <= pseudo_start and pseudo_end <= chunk_end)
        for pseudo_start, pseudo_end in pseudo_spans
    )


class TextProcessingPipeline:
    """
    Pipeline orchestrator for text processing.

    This class manages the sequence of text processing steps,
    including text chunking and assertion detection.
    """

    def __init__(
        self,
        language: str,
        chunking_pipeline_config: list[dict],
        assertion_config: dict,
        sbert_model_for_semantic_chunking: SentenceTransformer | None = None,
        rejoin_line_break_hyphens: bool = True,
    ):
        """
        Initialize the text processing pipeline.

        Args:
            language: ISO language code ('en', 'de', etc.)
            chunking_pipeline_config: List of dicts configuring the chunking pipeline.
                Example: [
                    {'type': 'paragraph'},
                    {'type': 'semantic', 'similarity_threshold': 0.4,
                     'min_sentences': 1, 'max_sentences': 3},
                    {'type': 'fine_grained_punctuation'}
                ]
            assertion_config: Dict configuring assertion detection.
                Example: {
                    'enable_keyword': True,
                    'enable_dependency': True,
                    'preference': 'dependency'
                }
            sbert_model_for_semantic_chunking: Pre-loaded SentenceTransformer model
                for semantic chunking (required if 'semantic' type is in the pipeline)
            rejoin_line_break_hyphens: Rejoin words split by a hyphen at a line
                break ("Entwick-\nlung") before chunking. Reported positions
                still index the text passed to ``process``.
        """
        self.language = normalize_language_code(language)
        self.chunking_pipeline_config = chunking_pipeline_config
        self.assertion_config = assertion_config
        self.sbert_model = sbert_model_for_semantic_chunking
        self.rejoin_line_break_hyphens = rejoin_line_break_hyphens

        # Create chunkers list
        self.chunkers = self._create_chunkers()

        # Create assertion detector
        self.assertion_detector = self._create_assertion_detector()

        logger.info(
            "Initialized TextProcessingPipeline with %s chunking stages and assertion detection config: %s",
            len(self.chunkers),
            _sanitize(str(assertion_config)),
        )

    def _create_chunkers(self) -> list[TextChunker]:
        """Create chunker instances based on configuration.

        Delegates the per-type construction to the registry in
        _chunker_registry.py so this method stays a thin loop.
        """
        from phentrieve.text_processing._chunker_registry import build_chunker

        chunkers: list[TextChunker] = []
        for stage_config in self.chunking_pipeline_config:
            if isinstance(stage_config, dict):
                chunker_type = stage_config.get("type", "unknown")
                chunker_config = stage_config.get("config") or {}
            else:
                chunker_type = stage_config
                chunker_config = {}

            chunker = build_chunker(
                chunker_type=chunker_type,
                chunker_config=chunker_config,
                language=self.language,
                sbert_model=self.sbert_model,
            )
            if chunker is None:
                logger.warning(
                    "Unknown chunker type '%s' in config, skipping",
                    _sanitize(chunker_type),
                )
                continue
            chunkers.append(chunker)

        if not chunkers:
            logger.warning(
                "No valid chunkers specified in config, using NoOpChunker as fallback."
            )
            chunkers.append(NoOpChunker(language=self.language))
        return chunkers

    def _create_assertion_detector(self) -> AssertionDetector:
        """
        Create assertion detector based on configuration.

        Returns:
            Initialized assertion detector
        """
        # Check if assertion detection is disabled
        if self.assertion_config.get("disable", False):
            # Return a placeholder detector that always returns AFFIRMED
            class PlaceholderDetector(AssertionDetector):
                def detect(self, text_chunk: str):
                    return AssertionStatus.AFFIRMED, {"detection_disabled": True}

            return PlaceholderDetector(language=self.language)

        # Extract configuration
        enable_keyword = self.assertion_config.get("enable_keyword", True)
        enable_dependency = self.assertion_config.get("enable_dependency", True)
        preference = self.assertion_config.get("preference", "dependency")

        # Create combined detector with the specified configuration
        return CombinedAssertionDetector(
            language=self.language,
            enable_keyword=enable_keyword,
            enable_dependency=enable_dependency,
            preference=preference,
        )

    def process(
        self, raw_text: str, include_positions: bool = False
    ) -> list[dict[str, Any]]:
        """
        Process raw text through the chunking pipeline and assertion detection.

        Args:
            raw_text: The raw text to process
            include_positions: If True, include start_char/end_char positions
                in output for each chunk (relative to raw_text)

        Returns:
            List of processed chunks with assertion information:
            [
                {
                    'text': str,                # The chunk text
                    'status': AssertionStatus,  # Enum value indicating assertion status
                    'assertion_details': Dict,  # Details about the assertion analysis
                    'source_indices': Dict,     # Tracking information about source
                    'start_char': int,          # Position in raw_text (if include_positions)
                    'end_char': int,            # Position in raw_text (if include_positions)
                },
                ...
            ]
        """
        if not raw_text or not raw_text.strip():
            logger.warning(
                "TextProcessingPipeline.process called with empty input text."
            )
            return []

        # Words split by a hyphen at a line break are rejoined before chunking
        # (#519). Chunks are located in this text (BEFORE any other
        # normalization); reported positions are mapped back to raw_text.
        rejoined = (
            rejoin_line_break_hyphens(raw_text)
            if self.rejoin_line_break_hyphens
            else RejoinedText(raw_text)
        )
        # Hard-wrapped lines are joined in place, so a sentence that runs over a
        # line break is still one sentence below; offsets do not change.
        document_text = join_wrapped_lines(rejoined.text, self.language)
        detects_assertions = not self.assertion_config.get("disable", False)
        negative_answers = (
            [
                a
                for a in find_form_answers(document_text, self.language)
                if a.is_negative
            ]
            if detects_assertions
            else []
        )
        # Same length as document_text; read by the assertion steps only.
        assertion_text = _mask_negative_answers(document_text, negative_answers)

        normalized_text = normalize_line_endings(document_text)
        current_segments_for_stage: list[str] = [normalized_text]

        # Simplified source tracking for this refactor:
        # Each element in current_source_info_list corresponds to a segment in current_segments_for_stage
        # It stores a list of strings describing the applied chunkers.
        current_source_info_list: list[list[str]] = [["initial_raw_text"]]

        for chunker_idx, chunker_instance in enumerate(self.chunkers):
            chunker_name = chunker_instance.__class__.__name__
            logger.debug(
                "Pipeline Stage %s: Applying %s to %s segment(s).",
                chunker_idx + 1,
                chunker_name,
                len(current_segments_for_stage),
            )

            input_segments_to_current_chunker = current_segments_for_stage
            input_source_info_to_current_chunker = current_source_info_list

            output_segments_from_chunker = chunker_instance.chunk(
                input_segments_to_current_chunker
            )

            # Basic source tracking update:
            # If a chunker doesn't change the number of segments, source info maps 1:1.
            # If it splits one segment into many, all new segments inherit and append the current chunker's name.
            # This is a simplification. True lineage is harder.
            # For now, we'll just track that this chunker was applied.
            # A more robust way would be for chunkers to also return source mapping.

            updated_source_info_list = []
            if (
                len(input_segments_to_current_chunker)
                == len(output_segments_from_chunker)
                and len(input_segments_to_current_chunker) > 0
            ):
                # Assume 1:1 mapping if segment count doesn't change
                for i, _ in enumerate(output_segments_from_chunker):
                    updated_source_info_list.append(
                        input_source_info_to_current_chunker[i] + [chunker_name]
                    )
            else:  # Segment count changed, apply new source info more generically
                for _ in output_segments_from_chunker:
                    # This is a simplification; ideally, we'd know which input segment(s) an output segment came from.
                    # For now, just indicate this chunker ran. A more complex approach would be needed for precise lineage.
                    updated_source_info_list.append([f"processed_by_{chunker_name}"])

            current_segments_for_stage = output_segments_from_chunker
            current_source_info_list = updated_source_info_list

            logger.debug(
                "Stage %s (%s) produced %s segment(s).",
                chunker_idx + 1,
                chunker_name,
                len(current_segments_for_stage),
            )

        if detects_assertions:
            # A chunk has one status, so a normal finding gets a chunk of its own.
            normality_cues = load_normality_cues(self.language)
            split_chunks = [
                (part, source_info)
                for whole, source_info in zip(
                    current_segments_for_stage, current_source_info_list, strict=True
                )
                for segment in _split_where_reading_changes(whole, self.language)
                for part in split_normality_contrast(
                    segment,
                    normality_cues,
                    self.language,
                    _postposed_negations(segment, self.language),
                )
            ]
            current_segments_for_stage = [part for part, _ in split_chunks]
            current_source_info_list = [info for _, info in split_chunks]

        final_raw_chunks_text_only: list[str] = current_segments_for_stage

        processed_chunks_with_assertion: list[dict[str, Any]] = []
        assertion_inputs: list[str] = []
        chunk_document_spans: list[tuple[int, int]] = []
        break_text = _mask_non_sentence_periods(assertion_text)
        search_start = 0  # Track position for sequential search (handles duplicates)

        for idx, final_text_chunk in enumerate(final_raw_chunks_text_only):
            # Locate the chunk in the original text. We always attempt this (not
            # only when include_positions is set) because the assertion detector
            # needs the chunk's surrounding sentence context: the final-chunk
            # cleaner strips leading negation cues ("no", "does not have") from the
            # chunk text, so detecting on the cleaned chunk alone loses polarity
            # (the C1 false-positive class). The span lets us recover the cue from
            # document_text without changing the retrieval/display chunk text.
            start_char, end_char = -1, -1
            assertion_context_start = search_start
            span = find_span_in_text(final_text_chunk, document_text, search_start)
            if span:
                start_char, end_char = span.start_char, span.end_char
                # Restore the within-sentence context that precedes this chunk
                # (where a stripped leading cue lives), bounded by the previous
                # chunk (search_start) and the current sentence so a following
                # concept's cue is not pulled into this chunk's scope.
                gap = break_text[search_start:start_char]
                last_terminator = max(
                    (gap.rfind(t) for t in _SENTENCE_BREAKS),
                    default=-1,
                )
                if last_terminator >= 0:
                    assertion_context_start = search_start + last_terminator + 1
                search_start = span.end_char  # Continue from end of found chunk

            cleaned_final_chunk = clean_internal_newlines_and_extra_spaces(
                final_text_chunk
            )
            if not cleaned_final_chunk:
                continue

            # Detect assertion over the chunk plus its restored leading context so
            # prepositional negation ("no X", "does not have X") is honored. Fall
            # back to the cleaned chunk when the span could not be located.
            assertion_input = cleaned_final_chunk
            if span and end_char > assertion_context_start:
                context_text = clean_internal_newlines_and_extra_spaces(
                    assertion_text[assertion_context_start:end_char]
                ).lstrip(_LEADING_BULLET)
                if context_text:
                    assertion_input = context_text

            assertion_inputs.append(assertion_input)

            source_info_for_chunk = (
                current_source_info_list[idx]
                if idx < len(current_source_info_list)
                else ["unknown_source"]
            )

            # "status" and "assertion_details" are filled in below, after one
            # batched assertion-detection call for all chunks (#410).
            chunk_document_spans.append((start_char, end_char))
            chunk_data: dict[str, Any] = {
                "text": cleaned_final_chunk,
                "status": None,
                "assertion_details": None,
                "source_indices": {"processing_stages": source_info_for_chunk},
            }

            # Only include positions when requested (backward compatibility)
            if include_positions:
                chunk_data["start_char"] = (
                    rejoined.original_start(start_char) if span else -1
                )
                chunk_data["end_char"] = rejoined.original_end(end_char) if span else -1

            processed_chunks_with_assertion.append(chunk_data)

        assertion_results = self.assertion_detector.detect_batch(assertion_inputs)
        pseudo_spans = pseudo_cue_spans(assertion_text, self.language)
        for chunk_data, chunk_span, (assertion_status, assertion_details) in zip(
            processed_chunks_with_assertion,
            chunk_document_spans,
            assertion_results,
            strict=True,
        ):
            if assertion_status is AssertionStatus.NEGATED and _splits_pseudo_cue(
                chunk_span, pseudo_spans
            ):
                assertion_status = AssertionStatus.AFFIRMED
                assertion_details = {**assertion_details, "negated_scope_texts": []}
            chunk_data["status"] = assertion_status
            chunk_data["assertion_details"] = assertion_details

        if detects_assertions:
            # "Ataxia (family history: no)": nobody else is meant.
            empty_histories = [
                (a.label_start, a.label_end)
                for a in negative_answers
                if document_text[a.label_start : a.label_end].lower() in HISTORY_CUES
            ]
            context = _SentenceContext(
                assertion_text, self.language, pseudo_spans + empty_histories
            )
            context.prefetch_sentences(
                processed_chunks_with_assertion, chunk_document_spans
            )
            _propagate_list_negation(
                context, processed_chunks_with_assertion, chunk_document_spans
            )
            _exclude_coordinated_subjects(
                context, processed_chunks_with_assertion, chunk_document_spans
            )
            _mark_family_experiencer(
                context, processed_chunks_with_assertion, chunk_document_spans
            )
            _apply_headings(
                document_text,
                context,
                processed_chunks_with_assertion,
                chunk_document_spans,
            )
            _apply_form_answers(
                processed_chunks_with_assertion,
                chunk_document_spans,
                document_text,
                [a for a in negative_answers if a.is_about_finding],
            )

        logger.info(
            "TextProcessingPipeline processed text into %s final asserted chunks.",
            len(processed_chunks_with_assertion),
        )
        return processed_chunks_with_assertion

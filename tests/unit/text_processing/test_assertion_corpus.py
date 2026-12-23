"""Assertion and experiencer of labelled findings, over layouts and languages."""

import re

import pytest

from phentrieve.text_processing.line_wrapping import join_wrapped_lines
from tests.unit.text_processing.assertion_corpus import CASES, Case
from tests.unit.text_processing.assertion_corpus_eval import (
    corpus_pipeline,
    finding_statuses,
)
from tests.unit.text_processing.assertion_corpus_validation import VALIDATION_CASES

pytestmark = pytest.mark.unit

ALL_CASES = [*CASES, *VALIDATION_CASES]

# Texts that are still read wrongly, per chunking configuration.
KNOWN_GAPS = {
    "default": {
        # "no A, B": B may go on with the list or be a finding of its own.
        "Noch kein freies Laufen, deutliche Hypotonie.",
        # Active voice: only the passive "was excluded" / "was ruled out" counts.
        "Renal ultrasound excluded renal cysts.",
        "Brain MRI ruled out a cerebellar atrophy. The gait is ataxic.",
        # "kidneys" is a chunk without the normality word.
        "The kidneys and liver were unremarkable.",
        # "no family history of A and no history of B": B stays with the family.
        "This is a 4 year old boy with a history of recurrent infections and\n"
        "failure to thrive. There is no family history of immunodeficiency\n"
        "and no\nhistory of eczema. Examination shows clubbing.",
    },
    # This configuration does not split sentences, so one chunk holds the
    # normal and the abnormal finding or both answers.
    "simple": {
        "Noch kein freies Laufen, deutliche Hypotonie.",
        "Renal ultrasound excluded renal cysts.",
        "Brain MRI ruled out a cerebellar atrophy. The gait is ataxic.",
        "This is a 4 year old boy with a history of recurrent infections and\n"
        "failure to thrive. There is no family history of immunodeficiency\n"
        "and no\nhistory of eczema. Examination shows clubbing.",
        "Normal birth length and severe microcephaly.",
        "Normal birth weight, later failure to thrive.",
        "Gehoor normaal, ernstige scoliose.",
        "Fever (no), cough (yes)",
    },
}


def _params(chunking: str) -> list:
    return [
        pytest.param(
            case,
            id=f"{index}-{case.category}-{case.language}",
            marks=pytest.mark.xfail(strict=True)
            if case.text in KNOWN_GAPS[chunking]
            else (),
        )
        for index, case in enumerate(ALL_CASES)
    ]


@pytest.mark.parametrize("case", _params("default"))
def test_default_chunking(case: Case) -> None:
    assert finding_statuses(case) == case.findings


@pytest.mark.parametrize("case", _params("simple"))
def test_simple_chunking(case: Case) -> None:
    assert finding_statuses(case, "simple") == case.findings


@pytest.mark.parametrize("chunking", ["default", "simple"])
def test_positions_index_the_input(chunking: str) -> None:
    for case in ALL_CASES:
        previous_end = 0
        for chunk in corpus_pipeline(case.language, chunking).process(
            case.text, include_positions=True
        ):
            start, end = chunk["start_char"], chunk["end_char"]
            assert previous_end <= start < end, case.text
            assert case.text[start:end].split() == chunk["text"].split()
            previous_end = end


def test_joining_lines_only_replaces_line_breaks() -> None:
    joined = 0
    for case in ALL_CASES:
        result = join_wrapped_lines(case.text, case.language)
        assert len(result) == len(case.text)
        assert re.sub(r"[\r\n]", " ", case.text) == re.sub(r"[\r\n]", " ", result)
        joined += result != case.text
    assert joined > 50


@pytest.mark.parametrize(
    "text",
    [
        "No seizures\nataxia since age 3",
        "no seizures\r\nataxia since age 3\r\nno tremor",
        "NO SEIZURES\nATAXIA",
        "- no evidence of seizures or absences since the last visit\n- ataxia",
        "Family history of\n\nataxia",
        "Seizures: no\nataxia: yes",
    ],
)
def test_list_lines_are_not_joined(text: str) -> None:
    assert join_wrapped_lines(text, "en") == text

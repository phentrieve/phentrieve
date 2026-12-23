"""Assertion and experiencer of labelled findings, over layouts and languages."""

import re

import pytest

from phentrieve.retrieval.api_helpers import detect_query_experiencer
from phentrieve.text_processing.config_resolver import KNOWN_CHUNK_STRATEGIES
from phentrieve.text_processing.line_wrapping import join_wrapped_lines
from tests.unit.text_processing.assertion_corpus import CASES, PRESENT, Case
from tests.unit.text_processing.assertion_corpus_eval import (
    corpus_pipeline,
    finding_statuses,
)
from tests.unit.text_processing.assertion_corpus_review import REVIEW_CASES
from tests.unit.text_processing.assertion_corpus_validation import VALIDATION_CASES

pytestmark = pytest.mark.unit

ALL_CASES = [*CASES, *VALIDATION_CASES, *REVIEW_CASES]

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


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("en", "Echo: no AS\nMitral regurgitation"),
        ("en", "No hepatitis A\nJaundice"),
        ("en", "Eyes: no ptosis, IOL in\nCleft palate"),
        (
            "en",
            "Diagnoses:\nChronic kidney disease stage 3 with renal hypodysplasia\n"
            "Diabetes mellitus type MODY5, currently not requiring any insulin\n"
            "hyperuricemia",
        ),
        (
            "de",
            "Diagnosen:\nCAKUT mit multizystischer Nierendysplasie links\n"
            "HNF1B-assoziierter Diabetes mellitus, derzeit nicht insulinpflichtig\n"
            "Hyperurik\u00e4mie\nHypomagnesi\u00e4mie",
        ),
        (
            "de",
            "Die Untersuchung war unauff\u00e4llig.\nKeine \u00d6deme, kein Aszites, keine "
            "Hepatosplenomegalie tastbar\nHerzinsuffizienz NYHA II",
        ),
        (
            "de",
            "Er wurde operiert.\nDie Mutation wurde bei den Eltern nicht "
            "nachgewiesen\nNierenzysten beidseits",
        ),
    ],
)
def test_diagnosis_lists_are_not_joined(language: str, text: str) -> None:
    assert join_wrapped_lines(text, language) == text


@pytest.mark.parametrize("strategy", KNOWN_CHUNK_STRATEGIES)
@pytest.mark.parametrize(
    ("language", "text", "finding"),
    [
        ("en", "No ataxia, tremor, or seizures. Scoliosis present.", "scoliosis"),
        ("de", "Keine Ataxie, Tremor oder Spastik. Skoliose rechts.", "skoliose"),
        ("fr", "Pas de toux ou dyspn\u00e9e. Scoliose droite.", "scoliose"),
    ],
)
def test_negation_ends_with_its_sentence(
    strategy: str, language: str, text: str, finding: str
) -> None:
    case = Case("sentence_end", language, text, {finding: PRESENT})
    assert finding_statuses(case, strategy) == case.findings


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "her brother has no seizures", True),
        ("en", "Family history of epilepsy", True),
        ("en", "epilepsy in his mother", True),
        ("en", "his mother noticed a ptosis", False),
        ("en", "child of healthy parents with ataxia", False),
        ("en", "parents healthy, ataxia since age 3", False),
        ("en", "no seizures", False),
        ("en", "cousin marriage", False),
        ("en", "a cousin with epilepsy", True),
        ("es", "prima facie autism", False),
        ("es", "prima con autismo", True),
        ("fr", "fils avec autisme", True),
        ("fr", "fille avec autisme", False),
        ("de", "Der Bruder hat keine Epilepsie.", True),
        ("de", "Laut Mutter keine Epilepsie", False),
        ("fr", "sa m\u00e8re a une \u00e9pilepsie", True),
        ("es", "su hermano tiene epilepsia", True),
        ("nl", "zijn broer heeft epilepsie", True),
    ],
)
def test_query_is_about_relative(language: str, text: str, expected: bool) -> None:
    owner = detect_query_experiencer(text, language)
    assert owner == ("family_history" if expected else "proband")

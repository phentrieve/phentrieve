"""The semantic chunker can cut "does not have hearing loss" right behind the verb."""

import pytest

from phentrieve.text_processing.pipeline import TextProcessingPipeline

pytest.importorskip("en_core_web_sm")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("text", "chunks", "status"),
    [
        (
            "The patient does not have hearing loss.",
            ["patient does not have", "hearing loss"],
            "negated",
        ),
        ("She does not have ataxia.", ["She does not have", "ataxia"], "negated"),
        ("He did not develop seizures.", ["He did not develop", "seizures"], "negated"),
        (
            "Seizures were not observed, ataxia.",
            ["Seizures were not observed", "ataxia"],
            "affirmed",
        ),
        (
            "She does not smoke, short stature.",
            ["She does not smoke", "short stature"],
            "affirmed",
        ),
        (
            "Headaches did not improve despite seizures.",
            ["Headaches did not improve", "despite seizures"],
            "affirmed",
        ),
    ],
)
def test_negated_verb_reaches_only_its_object(
    text: str, chunks: list[str], status: str
) -> None:
    class CutHere:
        def chunk(self, _segments: list[str]) -> list[str]:
            return chunks

    pipeline = TextProcessingPipeline(
        "en", [{"type": "sentence"}], {"disable": False}, None
    )
    pipeline.chunkers = [CutHere()]

    assert pipeline.process(text)[-1]["status"].value == status

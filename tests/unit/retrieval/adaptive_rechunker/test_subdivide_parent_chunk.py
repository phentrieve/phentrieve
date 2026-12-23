"""Tests for subdivide_parent_chunk."""

import pytest

from phentrieve.retrieval.adaptive_rechunker import (
    AdaptiveRechunkingConfig,
    subdivide_parent_chunk,
)


@pytest.fixture
def config():
    return AdaptiveRechunkingConfig(
        min_chunk_chars=20, max_sentences_per_subchunk=3, overlap_sentences=1
    )


def make_parent(text: str, start_char: int = 0) -> dict:
    return {
        "text": text,
        "status": "AFFIRMED",
        "assertion_details": {"trigger": "default"},
        "source_indices": {"processing_stages": ["paragraph", "sentence"]},
        "start_char": start_char,
        "end_char": start_char + len(text),
    }


class TestSubdivideParentChunk:
    def test_multi_sentence_parent_produces_subchunks(self, config):
        text = (
            "Patient has severe intellectual disability. "
            "He shows recurrent seizures since age 3. "
            "Brain MRI revealed cortical atrophy. "
            "Family history is unremarkable."
        )
        parent = make_parent(text)
        children = subdivide_parent_chunk(
            parent_chunk=parent, language="en", config=config, depth=1
        )
        assert len(children) >= 1
        # Every child preserves assertion_status.
        for child in children:
            assert child["status"] == "AFFIRMED"
            assert child["assertion_details"] == {"trigger": "default"}

    def test_single_sentence_parent_returns_empty(self, config):
        parent = make_parent("Patient has severe intellectual disability.")
        children = subdivide_parent_chunk(
            parent_chunk=parent, language="en", config=config, depth=1
        )
        # Either 0 (no useful split) or 1 (a single child equal to the
        # parent - filtered out).
        assert children == []

    def test_subchunks_track_depth_in_processing_stages(self, config):
        text = "First sentence here. Second sentence here. Third sentence."
        parent = make_parent(text)
        children = subdivide_parent_chunk(
            parent_chunk=parent, language="en", config=config, depth=2
        )
        assert len(children) >= 2
        for sentence in (
            "First sentence here.",
            "Second sentence here.",
            "Third sentence.",
        ):
            assert any(sentence in child["text"] for child in children)
        for child in children:
            stages = child.get("source_indices", {}).get("processing_stages", [])
            assert any("adaptive_rechunker_depth_2" in s for s in stages)

    def test_three_sentence_parent_covers_all_sentences_without_suffix_window(
        self, config
    ):
        text = (
            "First clinical finding here. "
            "Second clinical finding here. "
            "Third clinical finding here."
        )
        parent = make_parent(text)
        children = subdivide_parent_chunk(
            parent_chunk=parent, language="en", config=config, depth=1
        )
        assert len(children) == 2
        assert children[0]["text"] == (
            "First clinical finding here. Second clinical finding here."
        )
        assert children[1]["text"] == (
            "Second clinical finding here. Third clinical finding here."
        )

    def test_subchunks_offset_by_parent_start_char(self, config):
        text = (
            "Patient has severe intellectual disability. "
            "He shows recurrent seizures since age 3. "
            "Brain MRI revealed cortical atrophy. "
            "Family history is unremarkable."
        )
        parent = make_parent(text, start_char=100)
        children = subdivide_parent_chunk(
            parent_chunk=parent, language="en", config=config, depth=1
        )
        assert len(children) >= 1
        for child in children:
            assert child["start_char"] >= 100
            assert child["end_char"] <= 100 + len(text)

    def test_short_sentences_are_merged_and_not_dropped(self):
        config = AdaptiveRechunkingConfig(
            min_chunk_chars=80, max_sentences_per_subchunk=1, overlap_sentences=0
        )
        text = "Short. Tiny. " + "x" * 100 + ". " + "y" * 100 + ". Brief."
        parent = make_parent(text)
        children = subdivide_parent_chunk(
            parent_chunk=parent, language="en", config=config, depth=1
        )
        # Sentences shorter than min_chunk_chars (80) join a neighbour.
        assert [child["text"] for child in children] == [
            "Short. Tiny. " + "x" * 100 + ".",
            "y" * 100 + ". Brief.",
        ]
        for child in children:
            assert text[child["start_char"] : child["end_char"]] == child["text"]

    def test_parent_is_kept_when_only_one_sentence_is_long_enough(self):
        config = AdaptiveRechunkingConfig(
            min_chunk_chars=80, max_sentences_per_subchunk=1, overlap_sentences=0
        )
        parent = make_parent("Short. " + "x" * 100 + ". Tiny.")
        assert (
            subdivide_parent_chunk(
                parent_chunk=parent, language="en", config=config, depth=1
            )
            == []
        )

    @pytest.mark.parametrize("n_sentences", [2, 3, 5, 8])
    @pytest.mark.parametrize("max_sentences", [1, 2, 3])
    @pytest.mark.parametrize("overlap", [0, 1])
    @pytest.mark.parametrize("min_chars", [1, 30, 60])
    def test_children_cover_every_sentence(
        self, n_sentences, max_sentences, overlap, min_chars
    ):
        sentences = [
            f"Finding {i} " + "word " * (i * 5 % 9) + "seen."
            for i in range(n_sentences)
        ]
        config = AdaptiveRechunkingConfig(
            min_chunk_chars=min_chars,
            max_sentences_per_subchunk=max_sentences,
            overlap_sentences=overlap,
        )
        children = subdivide_parent_chunk(
            parent_chunk=make_parent(" ".join(sentences)),
            language="en",
            config=config,
            depth=1,
        )
        if children:
            assert len(children) > 1
            joined = " | ".join(child["text"] for child in children)
            assert all(sentence in joined for sentence in sentences)
            assert all(len(child["text"]) >= min_chars for child in children)

    def test_empty_parent_text_returns_empty(self, config):
        parent = make_parent("")
        children = subdivide_parent_chunk(
            parent_chunk=parent, language="en", config=config, depth=1
        )
        assert children == []

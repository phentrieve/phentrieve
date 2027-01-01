"""Integration test fixtures (real dependencies)."""

import pytest


@pytest.fixture(scope="module")
def real_embedding_model():
    """Real embedding model (cached at module scope)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

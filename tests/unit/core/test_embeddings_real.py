"""Real unit tests for embeddings module (actual code execution)."""

from unittest.mock import Mock, patch

import pytest

from phentrieve.config import DEFAULT_BIOLORD_MODEL
from phentrieve.embeddings import clear_model_registry, load_embedding_model
from phentrieve.retrieval.model_policy import lookup_release_model_spec

pytestmark = pytest.mark.unit

BIOLORD_REVISION = lookup_release_model_spec(DEFAULT_BIOLORD_MODEL).revision


class TestLoadEmbeddingModel:
    """Test load_embedding_model function with real logic execution."""

    def setup_method(self):
        """Clear registry before each test."""
        clear_model_registry()

    def teardown_method(self):
        """Clear registry after each test."""
        clear_model_registry()

    @patch("phentrieve.embeddings.SentenceTransformer")
    @patch("phentrieve.embeddings.torch.backends.mps.is_available")
    @patch("phentrieve.embeddings.torch.backends.mps.is_built")
    @patch("phentrieve.embeddings.torch.cuda.is_available")
    def test_default_model_cpu(
        self, mock_cuda, mock_mps_built, mock_mps_available, mock_st
    ):
        """Test loading default model on CPU when no GPU is available.

        This test ensures CPU is selected when both CUDA and MPS are unavailable.
        On macOS with Apple Silicon, MPS would be selected if not mocked.
        """
        # Arrange - simulate no GPU environment
        mock_cuda.return_value = False
        mock_mps_built.return_value = False
        mock_mps_available.return_value = False
        mock_model = Mock()
        mock_st.return_value = mock_model

        # Act
        load_embedding_model()

        # Assert
        mock_st.assert_called_once_with(
            DEFAULT_BIOLORD_MODEL, device="cpu", revision=BIOLORD_REVISION
        )
        mock_model.to.assert_called_once_with("cpu")

    @patch("phentrieve.embeddings.SentenceTransformer")
    @patch("phentrieve.embeddings.torch.backends.mps.is_available")
    @patch("phentrieve.embeddings.torch.backends.mps.is_built")
    @patch("phentrieve.embeddings.torch.cuda.is_available")
    def test_cuda_device_selection(
        self, mock_cuda, mock_mps_built, mock_mps_available, mock_st
    ):
        """Test CUDA device selection when available.

        Mocks all device checks for consistent cross-platform behavior.
        """
        # Arrange
        mock_cuda.return_value = True
        mock_mps_built.return_value = False
        mock_mps_available.return_value = False
        mock_model = Mock()
        mock_st.return_value = mock_model

        # Act
        load_embedding_model()

        # Assert
        mock_model.to.assert_called_once_with("cuda")

    @patch("phentrieve.embeddings.SentenceTransformer")
    @patch("phentrieve.embeddings.torch.cuda.is_available")
    def test_explicit_device_override(self, mock_cuda, mock_st):
        """Test explicit device parameter overrides auto-detection."""
        # Arrange
        mock_cuda.return_value = True  # CUDA available
        mock_model = Mock()
        mock_st.return_value = mock_model

        # Act
        load_embedding_model(device="cpu")

        # Assert
        mock_model.to.assert_called_once_with("cpu")  # Should use explicit CPU

    @patch("phentrieve.embeddings.SentenceTransformer")
    def test_biolord_model_uses_explicit_trust_policy(self, mock_st):
        """Test BioLORD model does not infer trust_remote_code from its name."""
        # Arrange
        mock_model = Mock()
        mock_st.return_value = mock_model

        # Act
        load_embedding_model(model_name=DEFAULT_BIOLORD_MODEL, device="cpu")

        # Assert
        mock_st.assert_called_once_with(
            DEFAULT_BIOLORD_MODEL, device="cpu", revision=BIOLORD_REVISION
        )

    @patch("phentrieve.embeddings.SentenceTransformer")
    def test_trust_remote_code_parameter(self, mock_st):
        """Test trust_remote_code parameter is respected."""
        # Arrange
        mock_model = Mock()
        mock_st.return_value = mock_model
        custom_model = "some-custom/model"

        # Act
        load_embedding_model(
            model_name=custom_model, trust_remote_code=True, device="cpu"
        )

        # Assert
        mock_st.assert_called_once_with(
            custom_model, trust_remote_code=True, device="cpu"
        )

    @patch("phentrieve.embeddings.SentenceTransformer")
    def test_standard_model_loading(self, mock_st):
        """Test standard model loading without trust_remote_code."""
        # Arrange
        mock_model = Mock()
        mock_st.return_value = mock_model
        standard_model = "sentence-transformers/all-MiniLM-L6-v2"

        # Act
        load_embedding_model(model_name=standard_model, device="cpu")

        # Assert
        mock_st.assert_called_once_with(standard_model, device="cpu")

    @patch("phentrieve.embeddings.SentenceTransformer")
    def test_pinned_revision_is_forwarded_to_sentence_transformers(self, mock_st):
        """Test that a release build can request an immutable model revision."""
        mock_model = Mock()
        mock_st.return_value = mock_model
        revision = "a" * 40

        load_embedding_model(
            model_name="sentence-transformers/test", revision=revision, device="cpu"
        )

        mock_st.assert_called_once_with(
            "sentence-transformers/test", device="cpu", revision=revision
        )

    @patch("phentrieve.embeddings.SentenceTransformer")
    def test_pinned_custom_code_revision_is_forwarded_to_sentence_transformers(
        self, mock_st
    ):
        mock_model = Mock()
        mock_st.return_value = mock_model

        load_embedding_model(
            model_name="example/custom",
            revision="a" * 40,
            code_revision="b" * 40,
            trust_remote_code=True,
            device="cpu",
        )

        mock_st.assert_called_once_with(
            "example/custom",
            device="cpu",
            revision="a" * 40,
            trust_remote_code=True,
            model_kwargs={"code_revision": "b" * 40},
        )

    @patch("phentrieve.embeddings.SentenceTransformer")
    @patch("phentrieve.embeddings.torch.cuda.is_available")
    def test_error_handling(self, mock_cuda, mock_st):
        """Test error handling when model loading fails."""
        # Arrange
        mock_cuda.return_value = False
        mock_st.side_effect = Exception("Model not found")

        # Act & Assert
        with pytest.raises(ValueError, match="Error loading SentenceTransformer model"):
            load_embedding_model(model_name="invalid-model")

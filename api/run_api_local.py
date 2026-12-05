#!/usr/bin/env python
"""
Local API Server Launcher for Phentrieve

This script sets up the necessary environment variables and data directories
before launching the FastAPI server using uvicorn.

Usage:
    python run_api_local.py
"""

import logging
import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def ensure_directory_exists(directory_path):
    """Create directory if it doesn't exist."""
    path = Path(directory_path)
    if not path.exists():
        logger.info(f"Creating directory: {path}")
        path.mkdir(parents=True, exist_ok=True)
    return path


def setup_environment():
    """Load environment variables and ensure directories exist."""
    api_dir = Path(__file__).parent
    project_root = api_dir.parent

    # Load environment from config file
    config_path = api_dir / "local_api_config.env"
    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        logger.info("Please create the configuration file based on the template.")
        sys.exit(1)

    # Local launcher supports both the API-specific env file and the repo root
    # .env used by development tooling. Existing process env still wins.
    load_dotenv(project_root / ".env", override=False)
    load_dotenv(config_path, override=True)

    # Get environment variables with defaults (resolve relative paths against api_dir
    # before launching uvicorn from project_root so ../data stays accurate).
    def _resolve_dir(raw_path: str) -> str:
        path = Path(raw_path)
        return str((api_dir / path).resolve() if not path.is_absolute() else path)

    data_root = _resolve_dir(
        os.environ.get("PHENTRIEVE_DATA_ROOT_DIR", str(Path.home() / ".phentrieve"))
    )
    data_dir = _resolve_dir(
        os.environ.get(
            "PHENTRIEVE_DATA_DIR",
            data_root,  # No longer appending hpo_core_data subdirectory.
        )
    )
    index_dir = _resolve_dir(
        os.environ.get("PHENTRIEVE_INDEX_DIR", os.path.join(data_root, "indexes"))
    )
    results_dir = _resolve_dir(
        os.environ.get("PHENTRIEVE_RESULTS_DIR", os.path.join(data_root, "results"))
    )

    os.environ["PHENTRIEVE_DATA_ROOT_DIR"] = data_root
    os.environ["PHENTRIEVE_DATA_DIR"] = data_dir
    os.environ["PHENTRIEVE_INDEX_DIR"] = index_dir
    os.environ["PHENTRIEVE_RESULTS_DIR"] = results_dir

    # Ensure directories exist
    ensure_directory_exists(data_root)
    ensure_directory_exists(data_dir)
    ensure_directory_exists(index_dir)
    ensure_directory_exists(results_dir)

    # Set PYTHONPATH to include the project root
    project_root = project_root.absolute()
    sys.path.insert(0, str(project_root))
    os.environ["PYTHONPATH"] = str(project_root)

    logger.info(f"Data Root: {data_root}")
    logger.info(f"Data Dir: {data_dir}")
    logger.info(f"Index Dir: {index_dir}")
    logger.info(f"Results Dir: {results_dir}")

    # Check if required data files exist
    hpo_db_file = Path(data_dir) / "hpo_data.db"
    if not hpo_db_file.exists():
        logger.warning(f"HPO database not found: {hpo_db_file}")
        logger.warning(
            "You may need to run 'phentrieve data prepare' to download HPO data."
        )


def main():
    """Set up environment and start the API server."""
    logger.info("Starting Phentrieve API server setup...")
    setup_environment()

    # API server configuration
    host = os.environ.get("API_HOST", "0.0.0.0")  # Listen on all interfaces
    port = int(os.environ.get("API_PORT", "8000"))  # Default to 8000

    logger.info(f"Starting uvicorn on {host}:{port}")
    logger.info("Press CTRL+C to stop the server")

    # Launch from project root as "api.main:app" (matching api/Dockerfile) so api/
    # is not on sys.path and api/mcp/ never shadows the third-party `mcp` package.
    api_dir = Path(__file__).resolve().parent
    project_root = api_dir.parent
    sys.path = [
        entry
        for entry in sys.path
        if entry not in {"", str(api_dir)} and Path(entry).resolve() != api_dir
    ]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    os.chdir(project_root)

    # Start uvicorn server
    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=True,
        reload_dirs=[str(api_dir)],
        log_level="info",
    )


if __name__ == "__main__":
    main()

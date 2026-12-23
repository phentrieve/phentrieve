# Installation

This guide covers the installation of Phentrieve for both users and developers.

## Prerequisites

*   **Python 3.11+** (Required by the current dependency stack)
*   **Git**
*   **Docker & Docker Compose** (Recommended for running the full stack)
*   **uv** (Recommended for fast Python dependency management)

## Method 1: Production/User Installation (Docker)

The easiest way to run Phentrieve is using the provided Docker configuration, which handles the API, Frontend, and database dependencies securely.

```bash
# Clone the repository
git clone https://github.com/phentrieve/phentrieve.git
cd phentrieve

# Copy the environment template; Docker Compose reads .env
cp .env.docker.template .env.docker
ln -s .env.docker .env

# Start the services on this machine (frontend: port 8080, API: port 8001)
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

On Linux, the data directory must be writable for the containers first; see
[Local Docker](../deployment/local-docker.md).

The Docker deployment includes:
- **API Server**: FastAPI backend, with HPO data and a vector index
- **Frontend**: Vue 3 application served via Nginx
- **Security Hardening**: Non-root users, read-only filesystems, dropped capabilities
- **Resource Limits**: Memory and CPU constraints to prevent resource exhaustion

For servers behind a reverse proxy, see [Docker & NPM](../deployment/docker-npm.md).

## Method 2: Developer Installation (Local)

For developers contributing to the codebase, we use `uv` for fast package management.

### 1. Install uv
If you haven't installed `uv` yet:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Alternatively, using pip:
```bash
pip install uv
```

### 2. Setup the Environment
We provide a `Makefile` to automate environment setup:

```bash
# Clone the repository
git clone https://github.com/phentrieve/phentrieve.git
cd phentrieve

# Install dependencies and create virtual environment automatically
make install-dev
```

This command runs `uv sync --all-extras`, installing:
- Core package dependencies, including ChromaDB and the English and German spaCy models
- Optional extras (API, MCP server, LLM providers, benchmarks, and others)
- Development tools (Ruff, mypy, pytest)

### 3. Verify Installation
Verify the installation directly through `uv run`:

```bash
uv run phentrieve --version
```

You should see output like:
```
Phentrieve CLI version: X.Y.Z
```

## Alternative Installation Methods

### Using pip (Not Recommended)

While `uv` is the supported primary workflow, you can still use `pip` as a
fallback if needed:

```bash
# Create virtual environment
python -m venv venv

# Install from source
venv/bin/pip install -e .                 # Windows: venv\Scripts\pip install -e .
venv/bin/pip install -e ".[api,mcp,llm]"  # with optional extras
```

Phentrieve is not published on PyPI. The available extras are listed under
`[project.optional-dependencies]` in `pyproject.toml`.

**Note**: This method is significantly slower and ignores the versions pinned in `uv.lock`.

## Next Steps

After successful installation:

1. Proceed to [Initial Setup](initial-setup.md) to prepare the HPO data and build the necessary indexes
2. Explore the [CLI Usage Guide](../user-guide/cli-usage.md) to learn about available commands
3. Review [Development Environment](../development/dev-environment.md) for contributing guidelines

!!! note "GPU Acceleration"
    Phentrieve supports GPU acceleration with CUDA for improved performance. If you have a compatible NVIDIA GPU, Phentrieve will automatically detect and use it. The Docker images run on the CPU only.

!!! tip "Performance"
    Using `uv` for dependency management provides:
    - 10-100x faster package installation
    - More reliable dependency resolution
    - Automatic virtual environment management
    - Better reproducibility via lockfiles

# Phentrieve API

This directory contains the FastAPI implementation for the Phentrieve project, providing RESTful API endpoints for HPO term querying, semantic similarity calculation, and health monitoring.

## Overview

The Phentrieve API provides a set of endpoints to interact with the Human Phenotype Ontology (HPO) data for:

- Querying research phenotype text to retrieve relevant HPO terms
- Calculating semantic similarity between HPO terms
- Retrieving configuration and model information
- Health check endpoint for monitoring

## API Structure

```
api/
├── dependencies.py       # FastAPI dependency injection utilities
├── main.py              # FastAPI application entry point
├── Dockerfile           # Container definition for production deployment
├── local_api_config.env # Local environment configuration
├── run_api_local.py     # Local development server script
├── routers/
│   ├── health.py               # Health check endpoints
│   ├── query_router.py         # HPO term querying endpoints
│   ├── similarity_router.py    # Semantic similarity endpoints
│   └── config_info_router.py   # Configuration information endpoint
└── schemas/
    ├── query_schemas.py          # Pydantic models for query API
    ├── similarity_schemas.py     # Pydantic models for similarity API
    └── config_info_schemas.py    # Pydantic models for configuration info API
```

## Running Locally

### Prerequisites

- Python 3.11+
- Phentrieve core package installed
- HPO data initialized

### Installation

1. Install required dependencies:

```bash
uv sync --extra api
```

2. Make sure HPO data is initialized (if not already done):

```bash
uv run phentrieve data prepare
uv run phentrieve index build
```

### Running the API Server

From the `api` directory, run:

```bash
uv run --project .. python run_api_local.py
```

This will:
1. Load environment variables from `local_api_config.env`
2. Ensure all required directories exist
3. Start the FastAPI server using uvicorn

### Configuration

Edit `local_api_config.env` to configure:

- Data directories
- Default models
- Hardware device (CPU/GPU)

Example configuration:

```
# Base directory for all Phentrieve data
PHENTRIEVE_DATA_ROOT_DIR=/path/to/phentrieve/data

# Data paths - PHENTRIEVE_DATA_DIR defaults to PHENTRIEVE_DATA_ROOT_DIR if not set
# hpo_data.db is located directly in the data root directory
PHENTRIEVE_DATA_DIR=${PHENTRIEVE_DATA_ROOT_DIR}
PHENTRIEVE_INDEX_DIR=${PHENTRIEVE_DATA_ROOT_DIR}/indexes
PHENTRIEVE_RESULTS_DIR=${PHENTRIEVE_DATA_ROOT_DIR}/results
```

Optional limits, read from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `PHENTRIEVE_MAX_CONCURRENT_INFERENCE` | 2 | Full-text runs at the same time |
| `PHENTRIEVE_MAX_CONCURRENT_QUERIES` | same as above | Extra slots reserved for `/query` |
| `PHENTRIEVE_MAX_CONCURRENT_LLM_RUNS` | 10 | LLM full-text runs at the same time |
| `PHENTRIEVE_SERVING_MODELS` | unset | Comma-separated models the server may load besides the default. If unset, retrieval accepts any allowlisted model that has an index, and semantic chunking the retrieval or the default model |

## Available Endpoints

### Health Check

- `GET /api/v1/health`: Health status of the API (`/api/v1/health/` and
  `/api/v1/system/health` remain as deprecated aliases)

### HPO Term Query

- `POST /api/v1/query/`: Query for HPO terms with JSON request body
- `GET /api/v1/query/`: Deprecated. The query text becomes part of the URL, which
  proxies and browsers record; use POST

### HPO Term Similarity

- `GET /api/v1/similarity/{term1_id}/{term2_id}`: Calculate semantic similarity between two HPO terms
  - Query parameter: `formula` (default: "hybrid")
  - Example: `/api/v1/similarity/HP:0001197/HP:0000750?formula=hybrid`

### Configuration Information

- `GET /api/v1/info`: Retrieve comprehensive system configuration information
  - Returns information about available models, default parameters, and system status
  - Useful for frontend applications to dynamically configure settings
  - Example response:
  ```json
  {
    "available_embedding_models": [
      {"id": "FremyCompany/BioLORD-2023-M", "description": "Domain-specific biomedical model", "is_default": true},
      {"id": "BAAI/bge-m3", "description": "Multilingual embedding model", "is_default": false}
    ],
    "default_embedding_model": "FremyCompany/BioLORD-2023-M",
    "default_parameters": {
      "similarity_threshold": 0.1,
      "top_k": 10,
      "similarity_formula": "hybrid",
      "language": "en"
    },
    "hpo_data_status": {
      "ancestors_loaded": true,
      "depths_loaded": true
    }
  }
  ```

## API Documentation

When running locally, API documentation is available at:

- Swagger UI: `http://localhost:8734/api/v1/docs`
- ReDoc: `http://localhost:8734/api/v1/redoc`

## Docker Deployment

For production deployment, use the provided Dockerfile from the repository root:

```bash
docker build -t phentrieve-api -f api/Dockerfile .
docker run -p 8000:8000 -v /path/to/data:/phentrieve_data_mount phentrieve-api
```

## Troubleshooting

### Missing HPO Data

If you see errors about missing HPO data files:

```
ERROR: HPO graph data (ancestors or depths) is critically unavailable.
```

Prepare the HPO data and build the index:

```bash
uv run phentrieve data prepare
uv run phentrieve index build
```

### Index Issues

If you encounter ChromaDB collection errors:

```
ERROR: DenseRetriever: Failed to connect to Chroma collection
```

Build the vector indexes:

```bash
uv run phentrieve index build
```

### Path Configuration

Make sure all paths in `local_api_config.env` use forward slashes (`/`) for best compatibility across platforms.

# Data Management

This page explains how Phentrieve manages data in different deployment scenarios and how to configure data directories.

## Data Directory Structure

Phentrieve organizes its data in a structured directory hierarchy:

```text
/your/data/dir/
├── hp.json             # HPO release as downloaded
├── hpo_data.db         # SQLite database with terms, hierarchy, and metadata
├── manifest.json       # HPO version, model, and checksums of the data
├── indexes/            # ChromaDB storage: one directory with one collection per model
├── disease_index/      # Disease and gene ranking (if enabled)
├── results/            # Benchmark results
├── hf_cache/           # Embedding models (Docker)
├── app/                # Accounts and quota databases of the API
└── sync_backups/       # Data replaced by a newer Docker image (see below)
```

## Configuration Options

### Environment Variables

- `PHENTRIEVE_DATA_ROOT_DIR`: Base directory for all Phentrieve data
- `PHENTRIEVE_DATA_DIR`: Directory of the HPO database
- `PHENTRIEVE_INDEX_DIR`: Directory for vector indexes
- `PHENTRIEVE_RESULTS_DIR`: Directory for benchmark results

### Docker Environment

For Docker deployments, specify the host data directory in your `.env.docker` file:

```
PHENTRIEVE_HOST_DATA_DIR=/path/to/your/data
```

This directory is mounted into the API container at `/phentrieve_data_mount`. With
`docker-compose.dev.yml`, it is always `./data`.

## Data Management Commands

### Preparing HPO Data

```bash
# Download and process HPO data
phentrieve data prepare
```

This command:
1. Downloads the official HPO data in JSON format
2. Processes it into the SQLite database `hpo_data.db`

Indexes belong to one HPO version. Rebuild them after preparing another version.

To install published data with an index instead, use `phentrieve data list-bundles` and
`phentrieve data download`.

### Building Indexes

```bash
# Build index for a specific model
phentrieve index build --model-name "FremyCompany/BioLORD-2023-M"

# Build indexes for all supported models
phentrieve index build --all-models
```

These commands create vector indexes in the configured index directory.

### Data Cleanup

There is no command that deletes data. `phentrieve index build --recreate` replaces the
index of a model. To start over, stop Phentrieve and delete `hpo_data.db`, `hp.json`,
`manifest.json`, and `indexes/` from the data directory. In a Docker data directory, also
delete `.embedded_bundle_id`.

## Persistent Storage Considerations

### Local Deployments

For local deployments, data is stored in the configured directories on your filesystem. By default, these are subdirectories of the current working directory or the location specified by `PHENTRIEVE_DATA_DIR`.

### Docker Deployments

For Docker deployments, data is persisted through volume mounts:

```yaml
volumes:
  - ${PHENTRIEVE_HOST_DATA_DIR}:/phentrieve_data_mount:rw
```

This ensures that data remains available between container restarts and updates.

### Updates of the Embedded Data

The published API image contains an HPO database and a vector index. When the container
starts, it compares them with the data directory and copies them there if the directory is
empty or if the image has other data (HPO version, model, or checksums):

- The replaced files, including indexes you built, are moved to
  `sync_backups/<UTC time>-<id>/` in the data directory. They are never deleted
  automatically; delete old backups when you no longer need them.
- During the update, the data directory needs free space for a second copy of the data.
- If the update fails or is interrupted, the previous data is restored and the update is
  tried again at the next start.
- Each image's data is applied once. If you install other data afterwards, or restore a
  backup, it is kept until an image with new data arrives.
- An index built in the data directory with `phentrieve index build` is kept as long as its
  HPO version matches the image.

To restore a backup, stop the containers and move its files back to the data directory.
Set `PHENTRIEVE_DATA_SYNC=false` to never update the data directory, or
`PHENTRIEVE_DATA_FORCE_SYNC=true` to replace its data at every start.

### Backup Recommendations

Regular backups of the data directories are recommended, especially:

- `app/`, if accounts are enabled: it holds the user database
- Vector indexes after building (these can be time-consuming to rebuild)
- Benchmark results

You can use standard filesystem backup tools for this purpose.

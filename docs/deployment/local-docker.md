# Local Docker Deployment

This page explains how to run Phentrieve on your own machine with Docker Compose for
testing and personal use. For servers behind a reverse proxy, see
[Docker & NPM](docker-npm.md) and the
[Docker Deployment Guide](https://github.com/phentrieve/phentrieve/blob/main/docs/DOCKER-DEPLOYMENT.md).

## Prerequisites

- Docker with Docker Compose 2
- Git for cloning the repository
- 8 GB of RAM or more for the embedding model
- About 10 GB of free disk space for images, HPO data, and the embedding model

## Quick Start

### Step 1: Clone the Repository

```bash
git clone https://github.com/phentrieve/phentrieve.git
cd phentrieve
```

### Step 2: Configure Environment

```bash
cp .env.docker.template .env.docker
ln -s .env.docker .env      # Docker Compose reads .env
```

The defaults work for a local setup.

### Step 3: Prepare Permissions (Linux Only)

The API runs as UID 10001 and must be able to write to `./data`, which the local setup
always uses:

```bash
mkdir -p data
sudo ./scripts/setup-docker-volumes.sh
sudo chown 10001 data       # the directory itself; the script covers its subdirectories
```

### Step 4: Start the Containers

`docker-compose.yml` alone is meant for servers: it publishes no ports and expects the
network of a reverse proxy. Add the development file for local use:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

`make docker-dev` runs the same command.

On first start, the API container copies the HPO database and the vector index that are
built into the image to `./data`, and then downloads the embedding model. Nothing needs to
be prepared by hand.

### Step 5: Access the Application

- Frontend: [http://localhost:8080](http://localhost:8080)
- API: [http://localhost:8001](http://localhost:8001)
- API documentation: [http://localhost:8001/docs](http://localhost:8001/docs)

Set `FRONTEND_PORT_HOST` and `API_PORT_HOST` in `.env.docker` to use other ports.

The development file also mounts the `api/` and `phentrieve/` directories into the API
container. Run `docker compose ... restart phentrieve_api` to apply code changes. For
development with hot reload, use
[`make dev-api` and `make dev-frontend`](../development/dev-environment.md) without Docker.

## Common Operations

The services are named `phentrieve_api` and `phentrieve_frontend`. `COMPOSE_FILE` saves
repeating both files:

```bash
export COMPOSE_FILE=docker-compose.yml:docker-compose.dev.yml

docker compose ps                        # status
docker compose logs -f                   # all logs
docker compose logs -f phentrieve_api    # logs of the API
docker compose down                      # stop
```

### Updating Phentrieve

```bash
git pull
docker compose pull
docker compose up -d
```

New images may bring new HPO data; see
[Data Management](data-management.md#updates-of-the-embedded-data).

## Troubleshooting

### Data Directory Permissions

If the API log shows `Permission denied` or `attempt to write a readonly database`:

```bash
sudo chown -R 10001:10001 ./data
```

### Network `npm_default` Not Found

Compose was started without `docker-compose.dev.yml`. See Step 4.

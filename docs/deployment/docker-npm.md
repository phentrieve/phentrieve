# Docker & Nginx Proxy Manager

This page explains how to run Phentrieve with Docker behind
[Nginx Proxy Manager](https://nginxproxymanager.com/) (NPM). All settings are described in
the [Docker Deployment Guide](https://github.com/phentrieve/phentrieve/blob/main/docs/DOCKER-DEPLOYMENT.md).
To try Phentrieve on your own machine, see [Local Docker](local-docker.md). To work on the
frontend, see [Development Environment](../development/dev-environment.md).

## Prerequisites

- Docker with Docker Compose 2
- A running Nginx Proxy Manager and the name of its Docker network (`docker network ls`)

## Setup Script

```bash
git clone https://github.com/phentrieve/phentrieve.git
cd phentrieve
bash setup_phentrieve.sh
```

The script creates `.env.docker`, checks the network, builds the API image, checks that the
API user can write to the data directory, prepares the HPO data, and prints the settings
for NPM. The steps below do the same by hand.

## Manual Setup

### Step 1: Configure Environment

```bash
cp .env.docker.template .env.docker
ln -s .env.docker .env      # Docker Compose reads .env
```

Edit `.env.docker`:

- `PHENTRIEVE_HOST_DATA_DIR`: host directory for all data
- `NPM_SHARED_NETWORK_NAME`: Docker network of NPM; it must exist
- `VITE_API_URL_PUBLIC`: public API URL, used when you build the frontend image yourself
- `CORS_EXTRA_ORIGINS`: public URL of the frontend

### Step 2: Prepare Permissions (Linux Only)

The API runs as UID 10001 and must be able to write to the data directory:

```bash
sudo mkdir -p /srv/phentrieve/data
sudo chown -R 10001:10001 /srv/phentrieve/data
```

### Step 3: Start the Containers

```bash
docker compose pull     # or: docker compose build
docker compose up -d
```

The API image contains the HPO database and a vector index and copies them to the data
directory on first start. Only for images built without data
(`PHENTRIEVE_BUNDLE_URL` set to an empty value), prepare them once:

```bash
docker compose run --rm phentrieve_api phentrieve data prepare
docker compose run --rm phentrieve_api phentrieve index build --model-name "FremyCompany/BioLORD-2023-M"
```

### Step 4: Add the Proxy Hosts in NPM

| Host | Forward Hostname | Forward Port |
| --- | --- | --- |
| Frontend | `phentrieve_frontend` | `8080` |
| API | `phentrieve_api` | `8000` |

The containers publish no ports on the host.

!!! warning "Access logs of the proxy"
    `GET /api/v1/query/` is deprecated because the clinical text becomes part of the URL.
    Links to the web interface can also contain it (`/?text=...`). The Phentrieve
    containers leave query strings out of their access logs, and the web interface tells
    browsers not to send them in the `Referer` header; another client that sends one can
    still put it into the nginx error log. Nginx Proxy Manager logs full URLs by default:
    use `POST /api/v1/query/`, as the web interface does, or disable access logs for both
    hosts with `access_log off;` in their advanced configuration.

## Updating the Deployment

```bash
git pull
docker compose pull     # or: docker compose build --pull
docker compose up -d
```

New images may bring new HPO data; see
[Data Management](data-management.md#updates-of-the-embedded-data).

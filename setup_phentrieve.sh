#!/bin/bash

# setup_phentrieve.sh - Comprehensive setup script for Phentrieve with Docker and NPM
# This script automates initial setup for Phentrieve deployment with Docker and Nginx Proxy Manager

# Exit on error
set -e

# Print colored output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== Phentrieve Docker + NPM Setup ===${NC}"
echo "This script will prepare your environment for running Phentrieve with Nginx Proxy Manager."

# --- Dependency Checks ---
echo -e "\n${YELLOW}Step 0: Checking Dependencies...${NC}"
if ! command -v docker &> /dev/null; then
    echo -e "${RED}Error: Docker is not installed. Please install Docker first.${NC}"
    echo "Visit https://docs.docker.com/get-docker/ for installation instructions."
    exit 1
fi
echo -e "${GREEN}✓ Docker is installed.${NC}"

# Determine docker compose command (V1 vs V2)
if docker compose version &> /dev/null; then
    COMPOSE_COMMAND="docker compose"
    echo "Using Docker Compose V2 (docker compose plugin)."
elif command -v docker-compose &> /dev/null; then
    COMPOSE_COMMAND="docker-compose"
    echo "Using Docker Compose V1 (docker-compose command)."
else
    echo -e "${RED}Error: Docker Compose is not installed. Please install Docker Compose first.${NC}"
    echo "Visit https://docs.docker.com/compose/install/ for installation instructions."
    exit 1
fi
echo -e "${GREEN}✓ Docker Compose is available (using '$COMPOSE_COMMAND').${NC}"

# Ensure we're in the repository root directory
if [ ! -f "docker-compose.yml" ] || [ ! -f "pyproject.toml" ]; then
    echo -e "${RED}Error: Key project files (docker-compose.yml, pyproject.toml) not found.${NC}"
    echo "Please ensure you are running this script from the Phentrieve repository root directory."
    exit 1
fi
echo -e "${GREEN}✓ Running from project root directory.${NC}"


# --- Environment Configuration ---
echo -e "\n${YELLOW}Step 1: Checking Docker Environment Configuration (.env.docker)...${NC}"
if [ ! -f ".env.docker" ]; then
    echo "'.env.docker' file not found. Creating from example..."
    if [ ! -f ".env.docker.template" ]; then
        echo -e "${RED}Error: '.env.docker.template' not found! Cannot create .env.docker.${NC}"
        exit 1
    fi
    cp .env.docker.template .env.docker
    echo -e "${GREEN}✓ Created .env.docker from template.${NC}"
    echo -e "${YELLOW}IMPORTANT: Review and edit '.env.docker'. Set PHENTRIEVE_HOST_DATA_DIR to where the data should live.${NC}"
    echo "   Ensure NPM_SHARED_NETWORK_NAME is set to NPM's actual default network (e.g., 'npm_default')."
    echo "   Set PHENTRIEVE_HOST_HF_CACHE_DIR if you want a custom location for model downloads."

    if command -v nano &> /dev/null; then
        echo "Opening .env.docker in nano for you. Save (Ctrl+O, Enter) and Exit (Ctrl+X) when done."
        sleep 2
        nano .env.docker
    else
        echo "Please manually edit the '.env.docker' file now."
        read -p "Press Enter once you have edited and saved .env.docker..."
    fi
fi

echo "Loading environment variables from .env.docker..."
if [ -f ".env.docker" ]; then
    set -o allexport
    source ".env.docker"
    set +o allexport
else
    echo -e "${RED}Error: .env.docker file is still missing after attempting to create it!${NC}"
    exit 1
fi

if [ -z "$PHENTRIEVE_HOST_DATA_DIR" ]; then
    echo -e "${RED}Error: PHENTRIEVE_HOST_DATA_DIR is not set in .env.docker.${NC}"
    exit 1
fi
# Compose resolves relative paths against the project directory, which is the current one
mkdir -p "$PHENTRIEVE_HOST_DATA_DIR"
PHENTRIEVE_HOST_DATA_DIR="$(cd "$PHENTRIEVE_HOST_DATA_DIR" && pwd)"
echo -e "${GREEN}✓ PHENTRIEVE_HOST_DATA_DIR is set to: $PHENTRIEVE_HOST_DATA_DIR${NC}"

# --- Host Directory Structure ---
echo -e "\n${YELLOW}Step 2: Ensuring Host Data Directory Structure...${NC}"
mkdir -p "$PHENTRIEVE_HOST_DATA_DIR/indexes"
# Defaults to a directory under PHENTRIEVE_HOST_DATA_DIR, as in docker-compose.yml
HOST_HF_CACHE_PATH="${PHENTRIEVE_HOST_HF_CACHE_DIR:-$PHENTRIEVE_HOST_DATA_DIR/hf_cache}"
mkdir -p "$HOST_HF_CACHE_PATH"
HOST_HF_CACHE_PATH="$(cd "$HOST_HF_CACHE_PATH" && pwd)"
echo -e "${GREEN}✓ Host data directory and Hugging Face cache ($HOST_HF_CACHE_PATH) checked/created.${NC}"


# --- Shared Docker Network with NPM ---
if [ -z "$NPM_SHARED_NETWORK_NAME" ]; then
    echo -e "${RED}Error: NPM_SHARED_NETWORK_NAME is not set in .env.docker. Please define it (e.g., 'npm_default').${NC}"
    exit 1
fi
echo -e "\n${YELLOW}Step 3: Checking Shared Docker Network '$NPM_SHARED_NETWORK_NAME'...${NC}"
if ! docker network inspect "$NPM_SHARED_NETWORK_NAME" &> /dev/null; then
    echo -e "${RED}Error: Docker network '$NPM_SHARED_NETWORK_NAME' does not exist.${NC}"
    echo "Docker Compose cannot start any service without it. Use the name of NPM's network, or create one:"
    echo "  docker network create $NPM_SHARED_NETWORK_NAME"
    echo "Then ensure NPM's docker-compose.yml connects to it, and run this script again."
    exit 1
else
    echo -e "${GREEN}✓ Docker network '$NPM_SHARED_NETWORK_NAME' found.${NC}"
fi

# --- Build Phentrieve API Image ---
echo -e "\n${YELLOW}Step 4: Building Phentrieve API Docker image (if needed)...${NC}"
$COMPOSE_COMMAND -f docker-compose.yml --env-file .env.docker build phentrieve_api
echo -e "${GREEN}✓ Phentrieve API image build process completed.${NC}"

# --- Volume Permissions ---
echo -e "\n${YELLOW}Step 5: Checking Volume Permissions...${NC}"
# The API runs as UID 10001 and must be able to write to both volumes. Run as a plain
# container: the compose service drops the capability that chown needs.
API_IMAGE="ghcr.io/phentrieve/phentrieve/api:latest" # `image:` in docker-compose.yml
CONTAINER_UID=10001
run_on_volumes() {
    docker run --rm --user "$1" --entrypoint "$2" \
        -v "$PHENTRIEVE_HOST_DATA_DIR:/data" -v "$HOST_HF_CACHE_PATH:/cache" "$API_IMAGE" "${@:3}"
}
NOT_WRITABLE="$(run_on_volumes "$CONTAINER_UID:$CONTAINER_UID" find /data /cache ! -writable -print -quit 2>&1 || true)"
if [ -n "$NOT_WRITABLE" ]; then
    echo "The API user (UID $CONTAINER_UID) cannot write to: $NOT_WRITABLE"
    echo "This changes the owner of everything in these directories to UID $CONTAINER_UID:"
    echo "  $PHENTRIEVE_HOST_DATA_DIR"
    echo "  $HOST_HF_CACHE_PATH"
    read -r -p "Continue? [y/N] " REPLY || REPLY=""
    if [[ ! "$REPLY" =~ ^[Yy]$ ]]; then
        echo -e "${RED}Stopped. Make the directories writable for UID $CONTAINER_UID and run this script again.${NC}"
        exit 1
    fi
    run_on_volumes 0:0 chown -R "$CONTAINER_UID:$CONTAINER_UID" /data /cache
fi
echo -e "${GREEN}✓ The API user can write to the data directories.${NC}"

# --- HPO Data and Index ---
echo -e "\n${YELLOW}Step 6: Preparing HPO Data and Index...${NC}"
run_api() {
    $COMPOSE_COMMAND -f docker-compose.yml --env-file .env.docker run --rm --no-deps phentrieve_api "$@"
}
in_volume() {
    docker run --rm --user "$CONTAINER_UID:$CONTAINER_UID" --entrypoint test \
        -v "$PHENTRIEVE_HOST_DATA_DIR:/data" "$API_IMAGE" -f "/data/$1"
}
# The container entrypoint first copies the data bundle built into the image, if there is
# one, to the volume. The commands below are only needed for images without a bundle.
run_api phentrieve --version

if in_volume hpo_data.db; then
    echo -e "${GREEN}✓ HPO database is present.${NC}"
else
    echo "The image contains no HPO data. Running 'phentrieve data prepare'..."
    run_api phentrieve data prepare
    echo -e "${GREEN}✓ HPO data preparation completed successfully.${NC}"
fi
if in_volume indexes/chroma.sqlite3; then
    echo -e "${GREEN}✓ A vector index is present.${NC}"
else
    INDEX_MODEL="${DEFAULT_SETUP_INDEX_MODEL:-FremyCompany/BioLORD-2023-M}"
    echo "The image contains no vector index. Building one for '$INDEX_MODEL'..."
    run_api phentrieve index build --model-name "$INDEX_MODEL"
    echo -e "${GREEN}✓ Index building completed successfully.${NC}"
fi

# --- Final Instructions ---
echo ""
echo -e "${GREEN}=== Phentrieve Setup Script Finished ===${NC}"
echo -e "\n${YELLOW}IMPORTANT NEXT STEPS:${NC}"
echo "1.  **DNS Configuration:** Ensure your DNS records point to this server's public IP for the domains:"
VITE_FRONTEND_URL_PUBLIC_VAL=${VITE_FRONTEND_URL_PUBLIC:-"YOUR_FRONTEND_DOMAIN (e.g., phentrieve.example.com)"}
VITE_API_URL_PUBLIC_VAL=${VITE_API_URL_PUBLIC:-"YOUR_API_DOMAIN (e.g., api.phentrieve.example.com)"}
VITE_API_URL_PUBLIC_BASE=$(echo $VITE_API_URL_PUBLIC_VAL | sed -E 's|/api/v1/?$||')

echo "    - Frontend: $VITE_FRONTEND_URL_PUBLIC_VAL"
echo "    - API:      $VITE_API_URL_PUBLIC_BASE"


echo -e "\n2.  **Nginx Proxy Manager Configuration (Web UI):**"
echo "    a. Access your NPM Web UI."
echo "    b. Ensure NPM's 'app' service is connected to the '$NPM_SHARED_NETWORK_NAME' Docker network."
echo "       (You might need to edit NPM's docker-compose.yml and restart it if not already done)."
echo "    c. Add a Proxy Host for the Phentrieve Frontend:"
echo "       - Domain Names: $(echo $VITE_FRONTEND_URL_PUBLIC_VAL | sed -E 's|https?://||')"
echo "       - Scheme: http"
echo "       - Forward Hostname / IP: phentrieve_frontend (Docker service name from Phentrieve's docker-compose.yml)"
echo "       - Forward Port: 8080 (Internal port of frontend's Nginx container)"
echo "       - SSL: Request a new SSL Certificate, enable 'Force SSL'."
echo "    d. Add another Proxy Host for the Phentrieve API:"
echo "       - Domain Names: $(echo $VITE_API_URL_PUBLIC_BASE | sed -E 's|https?://||')"
echo "       - Scheme: http"
echo "       - Forward Hostname / IP: phentrieve_api (Docker service name)"
echo "       - Forward Port: 8000 (Internal port of API's Uvicorn container)"
echo "       - SSL: Request a new SSL Certificate, enable 'Force SSL'."

echo -e "\n3.  **Start Phentrieve Application Stack:**"
echo "    Once DNS is propagated and NPM is configured, run from Phentrieve project root:"
echo "    $COMPOSE_COMMAND -f docker-compose.yml --env-file .env.docker up -d --build"

echo -e "\nAccess Phentrieve via your configured frontend domain (e.g., $VITE_FRONTEND_URL_PUBLIC_VAL)."
echo "API Swagger UI via its domain (e.g., ${VITE_API_URL_PUBLIC_BASE}/api/v1/docs)."

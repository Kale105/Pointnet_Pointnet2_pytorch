#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# deploy.sh — Deploy Twinner01 Inference API to Google Cloud Run (GPU)
#
# Prerequisites:
#   1. Google Cloud SDK installed and authenticated  (gcloud auth login)
#   2. A GCP project with billing enabled
#   3. Artifact Registry API and Cloud Run API enabled
#   4. A trained checkpoint .pth file available locally
#
# Usage:
#   chmod +x deploy.sh
#   ./deploy.sh                          # uses defaults
#   ./deploy.sh --project my-gcp-proj    # override project
#
# Environment variable overrides (or pass as flags):
#   GCP_PROJECT       — GCP project ID
#   GCP_REGION        — deployment region           (default: us-central1)
#   SERVICE_NAME      — Cloud Run service name      (default: twinner01-api)
#   IMAGE_NAME        — container image name        (default: twinner01-api)
#   CHECKPOINT_SRC    — local path to .pth file
#   GPU_TYPE          — Cloud Run GPU type           (default: nvidia-l4)
#   MACHINE_TYPE      — Cloud Run machine type       (default: g2-standard-4)
# ---------------------------------------------------------------------------
set -euo pipefail

# ── Defaults ───────────────────────────────────────────────────────────────
GCP_PROJECT="${GCP_PROJECT:-}"
GCP_REGION="${GCP_REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-twinner01-api}"
IMAGE_NAME="${IMAGE_NAME:-twinner01-api}"
CHECKPOINT_SRC="${CHECKPOINT_SRC:-log/twinner01_sem_seg/default/checkpoints/best_model.pth}"
GPU_TYPE="${GPU_TYPE:-nvidia-l4}"
MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-4}"

# ── Parse CLI flags ───────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --project)    GCP_PROJECT="$2"; shift 2;;
        --region)     GCP_REGION="$2"; shift 2;;
        --service)    SERVICE_NAME="$2"; shift 2;;
        --image)      IMAGE_NAME="$2"; shift 2;;
        --checkpoint) CHECKPOINT_SRC="$2"; shift 2;;
        --gpu-type)   GPU_TYPE="$2"; shift 2;;
        --machine)    MACHINE_TYPE="$2"; shift 2;;
        --cpu-only)   GPU_TYPE=""; MACHINE_TYPE=""; shift;;
        -h|--help)
            head -25 "$0" | tail -20
            exit 0;;
        *) echo "Unknown flag: $1"; exit 1;;
    esac
done

# ── Resolve project ───────────────────────────────────────────────────────
if [[ -z "$GCP_PROJECT" ]]; then
    GCP_PROJECT="$(gcloud config get-value project 2>/dev/null)"
fi
if [[ -z "$GCP_PROJECT" ]]; then
    echo "ERROR: No GCP project set. Pass --project <id> or run: gcloud config set project <id>"
    exit 1
fi

REGISTRY="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/cloud-run-source-deploy"
FULL_IMAGE="${REGISTRY}/${IMAGE_NAME}:latest"

echo "============================================================"
echo " Twinner01 Inference API — Cloud Deployment"
echo "============================================================"
echo " Project:     ${GCP_PROJECT}"
echo " Region:      ${GCP_REGION}"
echo " Service:     ${SERVICE_NAME}"
echo " Image:       ${FULL_IMAGE}"
echo " Checkpoint:  ${CHECKPOINT_SRC}"
if [[ -n "$GPU_TYPE" ]]; then
    echo " GPU:         ${GPU_TYPE} (${MACHINE_TYPE})"
else
    echo " GPU:         none (CPU-only)"
fi
echo "============================================================"

# ── Validate checkpoint ──────────────────────────────────────────────────
if [[ ! -f "$CHECKPOINT_SRC" ]]; then
    echo "ERROR: Checkpoint not found at: ${CHECKPOINT_SRC}"
    echo "       Pass --checkpoint <path> to specify the correct location."
    exit 1
fi

# ── Step 1: Create Artifact Registry repo if needed ──────────────────────
echo ""
echo "▶ Step 1/4 — Ensuring Artifact Registry repository exists..."
gcloud artifacts repositories describe cloud-run-source-deploy \
    --location="${GCP_REGION}" \
    --project="${GCP_PROJECT}" &>/dev/null || \
gcloud artifacts repositories create cloud-run-source-deploy \
    --repository-format=docker \
    --location="${GCP_REGION}" \
    --project="${GCP_PROJECT}" \
    --description="Docker images for Cloud Run"

# ── Step 2: Build & push image ───────────────────────────────────────────
echo ""
echo "▶ Step 2/4 — Building and pushing Docker image..."
echo "  (This uses Cloud Build — no local Docker daemon required)"

cd "$(dirname "$0")/.."   # move to project root

gcloud builds submit \
    --project="${GCP_PROJECT}" \
    --region="${GCP_REGION}" \
    --tag "${FULL_IMAGE}" \
    --timeout=1800 \
    --dockerfile=api/Dockerfile \
    --build-arg "CHECKPOINT_SRC=${CHECKPOINT_SRC}"

# ── Step 3: Deploy to Cloud Run ──────────────────────────────────────────
echo ""
echo "▶ Step 3/4 — Deploying to Cloud Run..."

DEPLOY_FLAGS=(
    --image "${FULL_IMAGE}"
    --project "${GCP_PROJECT}"
    --region "${GCP_REGION}"
    --port 8000
    --memory 8Gi
    --cpu 4
    --timeout 300
    --max-instances 3
    --min-instances 0
    --set-env-vars "MODEL_NAME=pointnet2_sem_seg,CHECKPOINT_PATH=/app/checkpoint/best_model.pth,GPU_ID=0"
    --allow-unauthenticated
)

if [[ -n "$GPU_TYPE" ]]; then
    DEPLOY_FLAGS+=(--gpu 1 --gpu-type "${GPU_TYPE}" --cpu-boost)
    if [[ -n "$MACHINE_TYPE" ]]; then
        DEPLOY_FLAGS+=(--machine-type "${MACHINE_TYPE}")
    fi
fi

gcloud run deploy "${SERVICE_NAME}" "${DEPLOY_FLAGS[@]}"

# ── Step 4: Print service URL ────────────────────────────────────────────
echo ""
echo "▶ Step 4/4 — Fetching service URL..."
SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" \
    --project="${GCP_PROJECT}" \
    --region="${GCP_REGION}" \
    --format="value(status.url)")

echo ""
echo "============================================================"
echo " ✅  Deployment complete!"
echo "============================================================"
echo ""
echo " Service URL:  ${SERVICE_URL}"
echo ""
echo " Health check:"
echo "   curl ${SERVICE_URL}/health"
echo ""
echo " Run inference:"
echo "   curl -X POST ${SERVICE_URL}/infer \\"
echo "     -F \"file=@scene.npy\" \\"
echo "     -o scene_colored.npy"
echo ""
echo "============================================================"

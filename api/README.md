# Twinner01 Inference API

FastAPI server that runs PointNet/PointNet++ semantic segmentation inference on uploaded `.npy` point clouds.

## Quick Start (local)

```bash
# Install dependencies
pip install -r api/requirements.txt

# Set environment variables (adjust paths to your setup)
export MODEL_NAME=pointnet2_sem_seg
export CHECKPOINT_PATH=log/twinner01_sem_seg/<your_experiment>/checkpoints/best_model.pth
export GPU_ID=0          # or "cpu" to run on CPU

# Start the server
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

## Quick Start (Docker)

```bash
# Build from the project root
docker build -f api/Dockerfile \
  --build-arg CHECKPOINT_SRC=log/twinner01_sem_seg/<your_experiment>/checkpoints/best_model.pth \
  -t twinner01-api .

# Run
docker run -p 8000:8000 --gpus all twinner01-api
```

## Endpoints

### `GET /health`

Returns model status and configuration.

### `POST /infer`

Upload a `.npy` point cloud and receive the colorized result.

**Parameters** (multipart form):

| Field | Type | Default | Description |
|---|---|---|---|
| `file` | file | *(required)* | `.npy` file — shape `(N,6)` or `(N,7)` |
| `npoint` | int | 4096 | Points per inference block |
| `block_size` | float | 1.0 | Sliding window block size |
| `stride` | float | 0.5 | Stride as fraction of block_size |

**Response**: `.npy` file download — shape `(N, 7)` `[X, Y, Z, R_pred, G_pred, B_pred, Label_pred]`

**Example**:
```bash
curl -X POST http://localhost:8000/infer \
  -F "file=@scene_01.npy" \
  -o scene_01_colored.npy
```

The response also includes headers:
- `X-Prediction-Summary` — per-class point counts
- `X-Total-Points` — total number of points processed

## Cloud Deployment (GCP Cloud Run)

### Prerequisites

1. [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) installed and authenticated
2. A GCP project with billing enabled
3. APIs enabled: Artifact Registry, Cloud Build, Cloud Run

```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable artifactregistry.googleapis.com cloudbuild.googleapis.com run.googleapis.com
```

### Deploy

```bash
# From the project root
chmod +x api/deploy.sh

# Deploy with defaults (GPU-enabled, us-central1)
./api/deploy.sh --checkpoint log/twinner01_sem_seg/<your_exp>/checkpoints/best_model.pth

# Deploy to a specific project/region
./api/deploy.sh \
  --project my-gcp-project \
  --region us-east1 \
  --checkpoint path/to/best_model.pth

# Deploy CPU-only (cheaper, no GPU)
./api/deploy.sh --cpu-only --checkpoint path/to/best_model.pth
```

### All flags

| Flag | Default | Description |
|---|---|---|
| `--project` | current `gcloud` project | GCP project ID |
| `--region` | `us-central1` | Deployment region |
| `--service` | `twinner01-api` | Cloud Run service name |
| `--checkpoint` | `log/.../best_model.pth` | Path to trained `.pth` file |
| `--gpu-type` | `nvidia-l4` | GPU type |
| `--machine` | `g2-standard-4` | Machine type |
| `--cpu-only` | — | Deploy without GPU |

### After deployment

The script prints the service URL. Test it with:

```bash
curl https://YOUR_SERVICE_URL/health
curl -X POST https://YOUR_SERVICE_URL/infer -F "file=@scene.npy" -o colored.npy
```

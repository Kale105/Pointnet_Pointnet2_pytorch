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

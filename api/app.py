"""
FastAPI backend for Twinner01 point cloud semantic segmentation inference.

Loads a trained PointNet/PointNet++ model at startup and exposes an HTTP
endpoint that accepts .npy point cloud uploads and returns colorized results.

Start with:
    uvicorn app:app --host 0.0.0.0 --port 8000
"""

import io
import os
import sys
import tempfile
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

# ---------------------------------------------------------------------------
# Path setup — make the project root importable so we can load models and
# the twinner01 config from their original locations.
# ---------------------------------------------------------------------------
API_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(API_DIR)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "examples", "twinner01"))

import importlib
from twinner01_classes_config import CLASS_COLORS, NUM_CLASSES, TWINNER01_CLASSES

# ---------------------------------------------------------------------------
# Configuration (environment variables with sensible defaults)
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "pointnet2_sem_seg")
CHECKPOINT_PATH = os.getenv(
    "CHECKPOINT_PATH",
    os.path.join(
        PROJECT_ROOT,
        "log", "twinner01_sem_seg", "default", "checkpoints", "best_model.pth",
    ),
)
GPU_ID = os.getenv("GPU_ID", "0")

# ---------------------------------------------------------------------------
# Global model reference (populated at startup)
# ---------------------------------------------------------------------------
_model = None
_device = None


# ===================================================================
# Inference helpers (ported from twinner01_inference.py)
# ===================================================================

def load_point_cloud(data: bytes):
    """Parse an in-memory .npy byte buffer.

    Returns
    -------
    points : ndarray (N, 6)  [X, Y, Z, R, G, B]
    labels : ndarray (N,) or None
    """
    buf = io.BytesIO(data)
    arr = np.load(buf)
    if arr.ndim != 2 or arr.shape[1] < 6:
        raise ValueError(
            f"Expected .npy with shape (N, 6) or (N, 7), got {arr.shape}"
        )
    points = arr[:, :6].astype(np.float64)
    labels = arr[:, 6].astype(np.int64) if arr.shape[1] >= 7 else None
    return points, labels


def build_blocks(points, num_point, block_size, stride_ratio):
    """Slide a window over the XY plane, returning blocks of point indices."""
    coord_min = np.min(points[:, :3], axis=0)
    coord_max = np.max(points[:, :3], axis=0)
    stride = block_size * stride_ratio

    blocks = []
    x_range = np.arange(coord_min[0], coord_max[0], stride)
    y_range = np.arange(coord_min[1], coord_max[1], stride)
    if len(x_range) == 0:
        x_range = np.array([coord_min[0]])
    if len(y_range) == 0:
        y_range = np.array([coord_min[1]])

    covered = np.zeros(len(points), dtype=bool)

    for cx in x_range:
        for cy in y_range:
            half = block_size / 2.0
            mask = (
                (points[:, 0] >= cx - half)
                & (points[:, 0] <= cx + half + block_size)
                & (points[:, 1] >= cy - half)
                & (points[:, 1] <= cy + half + block_size)
            )
            idxs = np.where(mask)[0]
            if len(idxs) == 0:
                continue
            center = np.array([cx + half, cy + half, 0.0])
            if len(idxs) >= num_point:
                sel = np.random.choice(idxs, num_point, replace=False)
            else:
                sel = np.random.choice(idxs, num_point, replace=True)
            covered[idxs] = True
            blocks.append((sel, center))

    uncovered = np.where(~covered)[0]
    if len(uncovered) > 0:
        center = np.mean(points[uncovered, :3], axis=0)
        if len(uncovered) >= num_point:
            sel = np.random.choice(uncovered, num_point, replace=False)
        else:
            sel = np.random.choice(uncovered, num_point, replace=True)
        blocks.append((sel, center))

    return blocks


def prepare_block_features(points, selected_indices, center, coord_max):
    """Build the 9-channel feature vector the model expects.

    Channels: [X-cx, Y-cy, Z, R/255, G/255, B/255, X/Xmax, Y/Ymax, Z/Zmax]
    """
    selected = points[selected_indices].copy()
    num_point = selected.shape[0]
    features = np.zeros((num_point, 9), dtype=np.float32)
    features[:, 6] = selected[:, 0] / (coord_max[0] + 1e-8)
    features[:, 7] = selected[:, 1] / (coord_max[1] + 1e-8)
    features[:, 8] = selected[:, 2] / (coord_max[2] + 1e-8)
    selected[:, 0] -= center[0]
    selected[:, 1] -= center[1]
    selected[:, 3:6] /= 255.0
    features[:, 0:6] = selected
    return features


def colorize(labels_pred):
    """Map predicted class labels → RGB using CLASS_COLORS."""
    colors = np.zeros((len(labels_pred), 3), dtype=np.float64)
    lut = {}
    for cls_name, cls_idx in zip(TWINNER01_CLASSES, range(NUM_CLASSES)):
        lut[cls_idx] = np.array(
            CLASS_COLORS.get(cls_name, [128, 128, 128]), dtype=np.float64
        )
    for i, lbl in enumerate(labels_pred):
        colors[i] = lut.get(int(lbl), np.array([128, 128, 128]))
    return colors


def run_inference(points, num_point, block_size, stride, model, device):
    """Run full sliding-window inference on a point cloud.

    Returns
    -------
    pred_labels : ndarray (N,)
    pred_colors : ndarray (N, 3)
    """
    N = len(points)
    coord_max = np.max(points[:, :3], axis=0)
    blocks = build_blocks(points, num_point, block_size, stride)
    vote_counts = np.zeros((N, NUM_CLASSES), dtype=np.float32)

    with torch.no_grad():
        for sel_indices, center in blocks:
            features = prepare_block_features(points, sel_indices, center, coord_max)
            inp = (
                torch.from_numpy(features)
                .unsqueeze(0)
                .float()
                .to(device)
                .transpose(2, 1)
            )
            seg_pred, _ = model(inp)
            pred = seg_pred.cpu().numpy()[0]  # (num_point, num_classes)
            for pt_i, global_idx in enumerate(sel_indices):
                vote_counts[global_idx] += pred[pt_i]

    pred_labels = np.argmax(vote_counts, axis=1).astype(np.int64)
    pred_colors = colorize(pred_labels)
    return pred_labels, pred_colors


# ===================================================================
# FastAPI app
# ===================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    global _model, _device

    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID

    if torch.cuda.is_available() and GPU_ID.lower() != "cpu":
        _device = torch.device("cuda")
    else:
        _device = torch.device("cpu")

    MODEL_MODULE = importlib.import_module(MODEL_NAME)
    _model = MODEL_MODULE.get_model(NUM_CLASSES).to(_device)

    if not os.path.isfile(CHECKPOINT_PATH):
        print(f"WARNING: checkpoint not found at {CHECKPOINT_PATH}")
        print("The /infer endpoint will fail until a valid checkpoint is provided.")
    else:
        ckpt = torch.load(CHECKPOINT_PATH, map_location=_device, weights_only=False)
        _model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint: {CHECKPOINT_PATH}")
        print(f"  Trained for {ckpt.get('epoch', '?')} epochs | "
              f"mIoU: {ckpt.get('mIoU', 'N/A')}")

    _model.eval()
    print(f"Model ready on {_device} — {NUM_CLASSES} classes: {TWINNER01_CLASSES}")

    yield  # app is running

    # Cleanup (nothing to do)


app = FastAPI(
    title="Twinner01 Point Cloud Inference API",
    description="Upload a .npy point cloud and receive a semantically colorized version.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------

@app.get("/health")
async def health():
    """Health / status check."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": str(_device),
        "num_classes": NUM_CLASSES,
        "classes": TWINNER01_CLASSES,
        "checkpoint": CHECKPOINT_PATH,
    }


@app.post("/infer")
async def infer(
    file: UploadFile = File(..., description="Input .npy point cloud file"),
    npoint: int = Form(4096, description="Points per inference block"),
    block_size: float = Form(1.0, description="Sliding window block size"),
    stride: float = Form(0.5, description="Stride as fraction of block_size"),
):
    """Run semantic segmentation inference on an uploaded point cloud.

    Accepts a `.npy` file with shape ``(N, 6)`` or ``(N, 7)`` and returns a
    colorized `.npy` file with shape ``(N, 7)`` — ``[X, Y, Z, R, G, B, Label]``.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Read the uploaded file
    raw = await file.read()
    try:
        points, gt_labels = load_point_cloud(raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid input file: {e}")

    N = len(points)

    # Run inference
    pred_labels, pred_colors = run_inference(
        points, npoint, block_size, stride, _model, _device
    )

    # Build output array: [X, Y, Z, R_pred, G_pred, B_pred, Label_pred]
    out = np.zeros((N, 7), dtype=np.float64)
    out[:, :3] = points[:, :3]
    out[:, 3:6] = pred_colors
    out[:, 6] = pred_labels.astype(np.float64)

    # Serialize to .npy in memory
    buf = io.BytesIO()
    np.save(buf, out)
    buf.seek(0)

    # Build per-class summary for response header
    summary_parts = []
    for ci in range(NUM_CLASSES):
        cnt = int(np.sum(pred_labels == ci))
        summary_parts.append(f"{TWINNER01_CLASSES[ci]}:{cnt}")
    summary = "; ".join(summary_parts)

    return Response(
        content=buf.read(),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": 'attachment; filename="result_colored.npy"',
            "X-Prediction-Summary": summary,
            "X-Total-Points": str(N),
        },
    )

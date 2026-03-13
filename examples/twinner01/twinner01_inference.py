"""
Twinner01 Inference Script for Custom Semantic Segmentation
Runs inference on a single point cloud file and outputs a colorized version.

Usage:
    python twinner01_inference.py --input path/to/scene.npy --log_dir your_experiment
"""

import argparse
import os
import sys
import importlib
import numpy as np
import torch
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))

from twinner01_classes_config import TWINNER01_CLASSES, NUM_CLASSES, CLASS_COLORS


def parse_args():
    parser = argparse.ArgumentParser('Twinner01 Semantic Segmentation Inference')
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input .npy point cloud file (N,7) [X,Y,Z,R,G,B,Label] '
                             'or (N,6) [X,Y,Z,R,G,B]')
    parser.add_argument('--output', type=str, default=None,
                        help='Path for output .npy file [default: <input>_colored.npy]')
    parser.add_argument('--model', type=str, default='pointnet2_sem_seg',
                        help='Model name [default: pointnet2_sem_seg]')
    parser.add_argument('--gpu', type=str, default='0',
                        help='GPU to use [default: 0]')
    parser.add_argument('--log_dir', type=str, required=True,
                        help='Experiment log directory (where trained model is saved)')
    parser.add_argument('--npoint', type=int, default=4096,
                        help='Points per block [default: 4096]')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth',
                        help='Checkpoint filename [default: best_model.pth]')
    parser.add_argument('--block_size', type=float, default=1.0,
                        help='Block size for sliding window [default: 1.0]')
    parser.add_argument('--stride', type=float, default=0.5,
                        help='Stride for sliding window as fraction of block_size [default: 0.5]')
    return parser.parse_args()


def load_point_cloud(filepath):
    """Load a .npy point cloud file.

    Returns:
        points: (N, 6) array [X, Y, Z, R, G, B]
        labels: (N,) array of ground-truth labels, or None if not available
    """
    data = np.load(filepath)
    if data.ndim != 2 or data.shape[1] < 6:
        raise ValueError(
            f"Expected .npy with shape (N, 6) or (N, 7), got {data.shape}")

    points = data[:, :6].astype(np.float64)

    labels = None
    if data.shape[1] >= 7:
        labels = data[:, 6].astype(np.int64)

    return points, labels


def build_blocks(points, num_point, block_size, stride_ratio):
    """Slide a window over the XY plane and return blocks of point indices.

    Each block samples exactly `num_point` points (with replacement if needed).
    Every point in the cloud is guaranteed to appear in at least one block.
    """
    coord_min = np.min(points[:, :3], axis=0)
    coord_max = np.max(points[:, :3], axis=0)

    stride = block_size * stride_ratio
    blocks = []  # list of (selected_indices, center_xyz)

    # Grid of block centres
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
                (points[:, 0] >= cx - half) & (points[:, 0] <= cx + half + block_size) &
                (points[:, 1] >= cy - half) & (points[:, 1] <= cy + half + block_size)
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

    # Ensure every point is covered — add extra blocks for uncovered points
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
    selected = points[selected_indices].copy()  # (num_point, 6)
    num_point = selected.shape[0]
    features = np.zeros((num_point, 9), dtype=np.float32)

    # Normalised room coordinates
    features[:, 6] = selected[:, 0] / (coord_max[0] + 1e-8)
    features[:, 7] = selected[:, 1] / (coord_max[1] + 1e-8)
    features[:, 8] = selected[:, 2] / (coord_max[2] + 1e-8)

    # Centre-relative XY
    selected[:, 0] -= center[0]
    selected[:, 1] -= center[1]

    # Normalise RGB to [0, 1]
    selected[:, 3:6] /= 255.0

    features[:, 0:6] = selected
    return features


def colorize(labels_pred):
    """Map predicted class labels to RGB colours using CLASS_COLORS."""
    colors = np.zeros((len(labels_pred), 3), dtype=np.float64)
    # Build label→colour LUT
    lut = {}
    for cls_name, cls_idx in zip(TWINNER01_CLASSES, range(NUM_CLASSES)):
        lut[cls_idx] = np.array(CLASS_COLORS.get(cls_name, [128, 128, 128]),
                                dtype=np.float64)
    for i, lbl in enumerate(labels_pred):
        colors[i] = lut.get(int(lbl), np.array([128, 128, 128]))
    return colors


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    experiment_dir = Path('./log/twinner01_sem_seg/') / args.log_dir

    # ---- Load input ----
    print(f"Loading point cloud from: {args.input}")
    points, gt_labels = load_point_cloud(args.input)
    N = len(points)
    print(f"  Points: {N}")
    if gt_labels is not None:
        print(f"  Ground-truth labels present (will be included for comparison)")

    coord_max = np.max(points[:, :3], axis=0)

    # ---- Load model ----
    MODEL = importlib.import_module(args.model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = MODEL.get_model(NUM_CLASSES).to(device)

    checkpoint_path = str(experiment_dir / 'checkpoints' / args.checkpoint)
    print(f"Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classifier.load_state_dict(checkpoint['model_state_dict'])
    classifier.eval()
    print(f"  Trained for {checkpoint.get('epoch', '?')} epochs | "
          f"mIoU: {checkpoint.get('mIoU', 'N/A')}")

    # ---- Build sliding-window blocks ----
    blocks = build_blocks(points, args.npoint, args.block_size, args.stride)
    print(f"  Created {len(blocks)} blocks (block_size={args.block_size}, "
          f"stride={args.stride})")

    # ---- Inference ----
    # Accumulate per-class votes per point
    vote_counts = np.zeros((N, NUM_CLASSES), dtype=np.float32)

    print("Running inference...")
    with torch.no_grad():
        for block_idx, (sel_indices, center) in enumerate(blocks):
            features = prepare_block_features(points, sel_indices, center,
                                              coord_max)
            # (1, num_point, 9) → (1, 9, num_point)
            input_tensor = torch.from_numpy(features).unsqueeze(0).float().to(device)
            input_tensor = input_tensor.transpose(2, 1)

            seg_pred, _ = classifier(input_tensor)
            pred = seg_pred.cpu().numpy()[0]  # (num_point, num_classes)

            # Accumulate softmax scores as votes
            for pt_i, global_idx in enumerate(sel_indices):
                vote_counts[global_idx] += pred[pt_i]

            if (block_idx + 1) % 50 == 0 or (block_idx + 1) == len(blocks):
                print(f"  Block {block_idx + 1}/{len(blocks)}")

    # Final prediction: argmax over accumulated votes
    pred_labels = np.argmax(vote_counts, axis=1).astype(np.int64)

    # ---- Colorize ----
    pred_colors = colorize(pred_labels)

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("INFERENCE RESULTS")
    print("=" * 60)
    print(f"{'Class':20s} | {'Count':>8s} | {'Percent':>7s}")
    print("-" * 60)
    for ci in range(NUM_CLASSES):
        cnt = int(np.sum(pred_labels == ci))
        pct = 100.0 * cnt / N if N > 0 else 0.0
        print(f"{TWINNER01_CLASSES[ci]:20s} | {cnt:8d} | {pct:6.2f}%")

    if gt_labels is not None:
        acc = np.sum(pred_labels == gt_labels) / float(N)
        print(f"\nGround-truth accuracy: {acc:.4f}")

    # ---- Save output ----
    if args.output is None:
        stem = os.path.splitext(args.input)[0]
        output_path = stem + "_colored.npy"
    else:
        output_path = args.output

    # Output: [X, Y, Z, R_pred, G_pred, B_pred, Label_pred]
    out_data = np.zeros((N, 7), dtype=np.float64)
    out_data[:, :3] = points[:, :3]
    out_data[:, 3:6] = pred_colors
    out_data[:, 6] = pred_labels.astype(np.float64)

    np.save(output_path, out_data)
    print(f"\nColored point cloud saved to: {output_path}")
    print("=" * 60)


if __name__ == '__main__':
    args = parse_args()
    main(args)

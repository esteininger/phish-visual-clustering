"""
cluster.py — HDBSCAN clustering + UMAP visualization of phishing embeddings.

Steps:
  1. Load composite embeddings
  2. UMAP → 50 dims
  3. HDBSCAN(min_cluster_size=5, min_samples=3)
  4. Save cluster assignments to data/clusters.json
  5. Generate thumbnail grids for top 10 clusters → output/cluster_grid_{id}.png
  6. Generate UMAP scatter plot → output/umap_plot.png

Usage:
    python cluster.py
"""

import json
from pathlib import Path

from sklearn.cluster import HDBSCAN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import umap
from PIL import Image
from tqdm import tqdm

DATA_DIR = Path("data")
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
METADATA_FILE = DATA_DIR / "metadata.jsonl"
OUTPUT_DIR = Path("output")

GRID_COLS = 4
MAX_IMAGES_PER_GRID = 20
THUMB_SIZE = (200, 150)
TOP_CLUSTERS = 10


def load_embeddings():
    composite_path = EMBEDDINGS_DIR / "composite.npy"
    scan_ids_path = EMBEDDINGS_DIR / "scan_ids.npy"

    if not composite_path.exists() or not scan_ids_path.exists():
        raise FileNotFoundError("Embeddings not found. Run embed.py first.")

    X = np.load(composite_path)
    scan_ids = np.load(scan_ids_path, allow_pickle=True)
    print(f"Loaded embeddings: {X.shape[0]} samples, {X.shape[1]} dims")
    return X, scan_ids


def load_metadata_index() -> dict:
    """Returns {scan_id: metadata_record}"""
    if not METADATA_FILE.exists():
        return {}
    index = {}
    with open(METADATA_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rec = json.loads(line)
                    index[rec["scan_id"]] = rec
                except (json.JSONDecodeError, KeyError):
                    pass
    return index


def run_umap(X: np.ndarray, n_components: int = 50) -> np.ndarray:
    print(f"Running UMAP: {X.shape} → {n_components}D...")
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
        verbose=False,
    )
    X_reduced = reducer.fit_transform(X)
    print(f"UMAP done. Shape: {X_reduced.shape}")
    return X_reduced


def run_umap_2d(X: np.ndarray) -> np.ndarray:
    """Separate 2D UMAP for plotting only."""
    print("Running 2D UMAP for visualization...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
        verbose=False,
    )
    return reducer.fit_transform(X)


def run_hdbscan(X_reduced: np.ndarray) -> np.ndarray:
    print("Running HDBSCAN...")
    clusterer = HDBSCAN(
        min_cluster_size=5,
        min_samples=3,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(X_reduced)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    print(f"HDBSCAN done. {n_clusters} clusters, {n_noise} noise points.")
    return labels


def print_cluster_summary(labels: np.ndarray, scan_ids: np.ndarray):
    from collections import Counter
    counts = Counter(labels.tolist())
    total = len(labels)
    n_noise = counts.get(-1, 0)
    clustered = total - n_noise

    print(f"\n{'='*50}")
    print(f"Cluster Summary ({total} total, {clustered} clustered, {n_noise} noise)")
    print(f"{'='*50}")

    cluster_ids = sorted([k for k in counts if k != -1], key=lambda k: -counts[k])
    for cid in cluster_ids:
        pct = 100 * counts[cid] / total
        print(f"  Cluster {cid:3d}: {counts[cid]:4d} samples ({pct:.1f}%)")

    print(f"  Noise (−1): {n_noise:4d} samples ({100*n_noise/total:.1f}%)")


def make_thumbnail_grid(scan_ids_in_cluster: list, cluster_id: int, metadata_index: dict):
    """Generate a grid of thumbnail images for a cluster."""
    images_to_show = scan_ids_in_cluster[:MAX_IMAGES_PER_GRID]
    loaded = []

    for sid in images_to_show:
        rec = metadata_index.get(sid, {})
        path = rec.get("screenshot_path") or str(SCREENSHOTS_DIR / f"{sid}.png")
        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail(THUMB_SIZE)
            # Pad to exact THUMB_SIZE
            padded = Image.new("RGB", THUMB_SIZE, (200, 200, 200))
            offset = ((THUMB_SIZE[0] - img.width) // 2, (THUMB_SIZE[1] - img.height) // 2)
            padded.paste(img, offset)
            loaded.append((padded, rec.get("domain", sid[:8])))
        except Exception:
            pass

    if not loaded:
        return

    n = len(loaded)
    cols = GRID_COLS
    rows = (n + cols - 1) // cols

    fig_w = cols * (THUMB_SIZE[0] / 100)
    fig_h = rows * (THUMB_SIZE[1] / 100) + 0.5  # header space
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h))

    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    fig.suptitle(f"Cluster {cluster_id} — {len(scan_ids_in_cluster)} screenshots", fontsize=10)

    idx = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r][c]
            if idx < len(loaded):
                img, label = loaded[idx]
                ax.imshow(img)
                ax.set_title(label[:20], fontsize=6)
                idx += 1
            ax.axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / f"cluster_grid_{cluster_id}.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()


def make_umap_plot(X_2d: np.ndarray, labels: np.ndarray, scan_ids: np.ndarray):
    """Scatter plot colored by cluster."""
    print("Generating UMAP scatter plot...")
    unique_labels = sorted(set(labels.tolist()))
    n_clusters = len([l for l in unique_labels if l != -1])

    cmap = plt.cm.get_cmap("tab20", max(n_clusters, 1))

    fig, ax = plt.subplots(figsize=(14, 10))

    # Noise points first (gray)
    noise_mask = labels == -1
    if noise_mask.any():
        ax.scatter(
            X_2d[noise_mask, 0], X_2d[noise_mask, 1],
            c="lightgray", s=8, alpha=0.4, label="Noise", zorder=1
        )

    # Cluster points
    cluster_ids = [l for l in unique_labels if l != -1]
    for i, cid in enumerate(cluster_ids):
        mask = labels == cid
        color = cmap(i % 20)
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            c=[color], s=12, alpha=0.7, zorder=2
        )

    ax.set_title(f"UMAP of Phishing Screenshots — {n_clusters} clusters, {noise_mask.sum()} noise", fontsize=13)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "umap_plot.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved UMAP plot → {out_path}")


def cluster_all():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, scan_ids = load_embeddings()
    metadata_index = load_metadata_index()

    # UMAP 50D for clustering
    X_50d = run_umap(X, n_components=min(50, X.shape[1], X.shape[0] - 2))

    # HDBSCAN
    labels = run_hdbscan(X_50d)

    # Save cluster assignments
    clusters = {str(sid): int(label) for sid, label in zip(scan_ids, labels)}
    clusters_path = DATA_DIR / "clusters.json"
    with open(clusters_path, "w") as f:
        json.dump(clusters, f, indent=2)
    print(f"\nSaved cluster assignments → {clusters_path}")

    print_cluster_summary(labels, scan_ids)

    # Group scan_ids by cluster
    from collections import defaultdict
    cluster_groups = defaultdict(list)
    for sid, label in zip(scan_ids, labels):
        cluster_groups[int(label)].append(str(sid))

    # Top 10 largest clusters (excluding noise)
    top_clusters = sorted(
        [(cid, ids) for cid, ids in cluster_groups.items() if cid != -1],
        key=lambda x: -len(x[1])
    )[:TOP_CLUSTERS]

    print(f"\nGenerating thumbnail grids for top {len(top_clusters)} clusters...")
    for cid, sids in tqdm(top_clusters, desc="Grids"):
        make_thumbnail_grid(sids, cid, metadata_index)

    # 2D UMAP for visualization
    X_2d = run_umap_2d(X)
    make_umap_plot(X_2d, labels, scan_ids)

    print("\nDone. Results in output/")


if __name__ == "__main__":
    cluster_all()

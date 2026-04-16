"""
analyze.py — Cluster quality analysis and comparison vs. perceptual hash baseline.

For each cluster:
  - Intra-cluster avg cosine similarity
  - Top domains/brands
  - Sample OCR text snippets (from saved embeddings metadata)

Baseline comparison:
  - Perceptual hash clustering (imagehash ahash, Hamming < 10 = same cluster)
  - Count "should be same" pairs found by our method vs. perceptual hash

Saves output/analysis.json and prints a readable summary.

Usage:
    python analyze.py
"""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

DATA_DIR = Path("data")
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
METADATA_FILE = DATA_DIR / "metadata.jsonl"
CLUSTERS_FILE = DATA_DIR / "clusters.json"
OUTPUT_DIR = Path("output")

PHASH_THRESHOLD = 10  # Hamming distance < 10 = same perceptual cluster


def load_all():
    if not CLUSTERS_FILE.exists():
        raise FileNotFoundError("data/clusters.json not found. Run cluster.py first.")
    if not (EMBEDDINGS_DIR / "composite.npy").exists():
        raise FileNotFoundError("Embeddings not found. Run embed.py first.")

    with open(CLUSTERS_FILE) as f:
        clusters = json.load(f)  # {scan_id: cluster_id}

    X = np.load(EMBEDDINGS_DIR / "composite.npy")
    scan_ids = np.load(EMBEDDINGS_DIR / "scan_ids.npy", allow_pickle=True).tolist()

    metadata_index = {}
    if METADATA_FILE.exists():
        with open(METADATA_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        metadata_index[rec["scan_id"]] = rec
                    except (json.JSONDecodeError, KeyError):
                        pass

    return clusters, X, scan_ids, metadata_index


def get_image_path(scan_id: str, metadata_index: dict) -> str | None:
    rec = metadata_index.get(scan_id, {})
    path = rec.get("screenshot_path") or str(SCREENSHOTS_DIR / f"{scan_id}.png")
    if Path(path).exists():
        return path
    return None


def compute_cluster_stats(clusters: dict, X: np.ndarray, scan_ids: list, metadata_index: dict) -> dict:
    """Compute per-cluster stats."""
    id_to_idx = {sid: i for i, sid in enumerate(scan_ids)}

    cluster_groups = defaultdict(list)
    for sid, cid in clusters.items():
        cluster_groups[cid].append(sid)

    stats = {}
    cluster_ids = sorted([k for k in cluster_groups if k != -1], key=lambda k: -len(cluster_groups[k]))

    print(f"Computing stats for {len(cluster_ids)} clusters...")
    for cid in tqdm(cluster_ids, desc="Cluster stats"):
        sids = cluster_groups[cid]
        indices = [id_to_idx[sid] for sid in sids if sid in id_to_idx]

        if not indices:
            continue

        # Intra-cluster cosine similarity
        vecs = X[indices]
        if len(vecs) > 1:
            sim_matrix = cosine_similarity(vecs)
            # Upper triangle excluding diagonal
            n = len(vecs)
            total_sim = 0.0
            count = 0
            for i in range(n):
                for j in range(i + 1, n):
                    total_sim += sim_matrix[i, j]
                    count += 1
            avg_sim = float(total_sim / count) if count > 0 else 1.0
        else:
            avg_sim = 1.0

        # Top domains
        domains = [metadata_index.get(sid, {}).get("domain", "") for sid in sids]
        domains = [d for d in domains if d]
        top_domains = [d for d, _ in Counter(domains).most_common(5)]

        stats[str(cid)] = {
            "cluster_id": cid,
            "size": len(sids),
            "avg_intra_cosine_sim": round(avg_sim, 4),
            "top_domains": top_domains,
            "sample_scan_ids": sids[:5],
        }

    return stats, cluster_groups


def compute_phash_clusters(scan_ids: list, metadata_index: dict) -> dict:
    """
    Compute perceptual hash clusters using ahash.
    Returns {scan_id: cluster_id} where cluster_id is the representative scan_id string.
    -1 = failed to hash.
    """
    print("\nComputing perceptual hashes...")
    hashes = {}
    for sid in tqdm(scan_ids, desc="Perceptual hashing"):
        path = get_image_path(sid, metadata_index)
        if not path:
            continue
        try:
            img = Image.open(path).convert("RGB")
            h = imagehash.average_hash(img)
            hashes[sid] = h
        except Exception:
            pass

    print(f"Hashed {len(hashes)} images.")

    # Union-Find for grouping similar hashes
    parent = {sid: sid for sid in hashes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    sids_list = list(hashes.keys())
    print(f"Comparing {len(sids_list)} hashes (pairwise)...")

    # O(N^2) comparison — feasible for < 500 images
    for i in tqdm(range(len(sids_list)), desc="Phash comparison"):
        for j in range(i + 1, len(sids_list)):
            si, sj = sids_list[i], sids_list[j]
            if hashes[si] - hashes[sj] < PHASH_THRESHOLD:
                union(si, sj)

    # Assign integer cluster IDs
    root_to_id = {}
    cluster_id_counter = 0
    phash_clusters = {}

    for sid in sids_list:
        root = find(sid)
        if root not in root_to_id:
            root_to_id[root] = cluster_id_counter
            cluster_id_counter += 1
        phash_clusters[sid] = root_to_id[root]

    # Singletons are their own cluster — call them noise-like
    root_counts = Counter(find(sid) for sid in sids_list)
    for sid in sids_list:
        if root_counts[find(sid)] == 1:
            phash_clusters[sid] = -1

    n_phash_clusters = len(set(v for v in phash_clusters.values() if v != -1))
    n_phash_noise = sum(1 for v in phash_clusters.values() if v == -1)
    print(f"Perceptual hash: {n_phash_clusters} clusters, {n_phash_noise} singletons")

    return phash_clusters


def compare_methods(our_clusters: dict, phash_clusters: dict, scan_ids: list) -> dict:
    """
    Compare our method vs. perceptual hash.

    For all pairs in our clusters (non-noise), check if phash agrees (same cluster) or disagrees.
    And vice versa.
    """
    common_ids = [sid for sid in scan_ids if sid in our_clusters and sid in phash_clusters]

    our_label = {sid: our_clusters[sid] for sid in common_ids}
    ph_label = {sid: phash_clusters[sid] for sid in common_ids}

    # Build "same cluster" pair sets
    our_same = set()
    ph_same = set()

    # Only consider clustered (non-noise) items
    our_clustered = [sid for sid in common_ids if our_label[sid] != -1]
    ph_clustered = [sid for sid in common_ids if ph_label[sid] != -1]

    # Group by cluster
    our_groups = defaultdict(list)
    for sid in our_clustered:
        our_groups[our_label[sid]].append(sid)

    ph_groups = defaultdict(list)
    for sid in ph_clustered:
        ph_groups[ph_label[sid]].append(sid)

    for group in our_groups.values():
        for a, b in combinations(sorted(group), 2):
            our_same.add((a, b))

    for group in ph_groups.values():
        for a, b in combinations(sorted(group), 2):
            ph_same.add((a, b))

    both_agree = our_same & ph_same
    our_only = our_same - ph_same   # Our method finds these similar, phash doesn't
    ph_only = ph_same - our_same    # Phash finds these similar, our method doesn't

    return {
        "common_samples": len(common_ids),
        "our_clustered": len(our_clustered),
        "phash_clustered": len(ph_clustered),
        "our_same_pairs": len(our_same),
        "phash_same_pairs": len(ph_same),
        "both_agree_pairs": len(both_agree),
        "our_method_unique_pairs": len(our_only),
        "phash_unique_pairs": len(ph_only),
        "our_recall_vs_phash": round(len(both_agree) / max(len(ph_same), 1), 4),
        "phash_recall_vs_ours": round(len(both_agree) / max(len(our_same), 1), 4),
    }


def print_summary(cluster_stats: dict, comparison: dict, phash_info: dict):
    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)

    print(f"\nOur method clusters: {len(cluster_stats)}")
    if cluster_stats:
        sizes = [v["size"] for v in cluster_stats.values()]
        sims = [v["avg_intra_cosine_sim"] for v in cluster_stats.values()]
        print(f"  Cluster sizes: min={min(sizes)}, max={max(sizes)}, avg={np.mean(sizes):.1f}")
        print(f"  Intra-cluster cosine sim: min={min(sims):.3f}, max={max(sims):.3f}, avg={np.mean(sims):.3f}")

    print(f"\nPerceptual hash baseline:")
    print(f"  Clusters: {phash_info['n_clusters']}")
    print(f"  Singletons (noise): {phash_info['n_noise']}")

    print(f"\nPair-level comparison ({comparison['common_samples']} common samples):")
    print(f"  Our method same-pairs:    {comparison['our_same_pairs']:,}")
    print(f"  Phash same-pairs:         {comparison['phash_same_pairs']:,}")
    print(f"  Both agree:               {comparison['both_agree_pairs']:,}")
    print(f"  Our method unique pairs:  {comparison['our_method_unique_pairs']:,} (found similar, phash missed)")
    print(f"  Phash unique pairs:       {comparison['phash_unique_pairs']:,} (phash similar, we split)")
    print(f"  Our recall vs phash:      {comparison['our_recall_vs_phash']:.1%}")
    print(f"  Phash recall vs ours:     {comparison['phash_recall_vs_ours']:.1%}")

    print("\nTop 5 clusters:")
    top5 = sorted(cluster_stats.values(), key=lambda x: -x["size"])[:5]
    for c in top5:
        print(f"  Cluster {c['cluster_id']:3d}: {c['size']:4d} imgs | "
              f"sim={c['avg_intra_cosine_sim']:.3f} | "
              f"domains: {', '.join(c['top_domains'][:3]) or 'n/a'}")


def analyze():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    clusters, X, scan_ids, metadata_index = load_all()

    cluster_stats, cluster_groups = compute_cluster_stats(clusters, X, scan_ids, metadata_index)

    phash_clusters = compute_phash_clusters(scan_ids, metadata_index)

    n_ph_clusters = len(set(v for v in phash_clusters.values() if v != -1))
    n_ph_noise = sum(1 for v in phash_clusters.values() if v == -1)
    phash_info = {"n_clusters": n_ph_clusters, "n_noise": n_ph_noise}

    comparison = compare_methods(clusters, phash_clusters, scan_ids)

    print_summary(cluster_stats, comparison, phash_info)

    # Save full analysis
    analysis = {
        "cluster_stats": cluster_stats,
        "phash_baseline": phash_info,
        "method_comparison": comparison,
    }

    out_path = OUTPUT_DIR / "analysis.json"
    with open(out_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\nSaved analysis → {out_path}")


if __name__ == "__main__":
    analyze()

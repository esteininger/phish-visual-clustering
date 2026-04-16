# Phishing Visual Campaign Clustering

**Reproducible pipeline** for clustering phishing screenshots using multi-layer visual decomposition.

Built as a POC to demonstrate that embedding-based visual fingerprinting outperforms perceptual hashing and DOM template pivoting for phishing campaign attribution.

→ **Live results: [phish-intel.mxp.co](https://phish-intel.mxp.co)**

---

## Results (291 screenshots, Apr 16 2026)

| | Our Method | Perceptual Hash Baseline |
|---|---|---|
| Clusters found | **12** | 21 |
| Noise / singletons | **0.3%** (1/291) | 14.1% (41/291) |
| Same-campaign pairs detected | **7,935** | 4,796 |
| Pairs uniquely found by us | **+4,935** | — |
| Centroid assignment accuracy | **100%** (20/20) | — |

Key findings:
- **Cluster 1** (61 pages, sim=0.826): EdgeOne mass deployment — 61 randomized subdomains in 35 minutes, same kit
- **Cluster 3** (34 pages, sim=0.962): nip.io subdomain spray → single IP as kill switch
- **Cluster 9** (99 pages): appears loose but sub-clustering reveals 12 real sub-campaigns (Wix kits, crypto scams, OpSim series)

---

## Pipeline

```
Screenshots (PNG/JPEG)
    │
    ▼
Layer Decomposition
    ├── Full-page visual     DINOv2-base CLS token         (768d, weight 0.35)
    ├── Text & copy          pytesseract + MiniLM-L6       (384d, weight 0.30)
    ├── Edge layout hash     Canny → 32×32 flatten         (1024d, weight 0.20)
    ├── Color palette        K-Means k=5 on pixels         (15d, weight 0.10)
    └── Form score           Contour detection             (1d, weight 0.05)
    │
    ▼
Composite vector (2,192d) — unit-norm per layer, then weighted concat
    │
    ▼
UMAP (→ 50d) + HDBSCAN (min_cluster_size=5, min_samples=3)
    │
    ▼
Clusters + centroids + thumbnail grids
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Collect screenshots from urlscan.io (free public API)
python collect.py --max 300

# 3. Extract embeddings (DINOv2 + OCR + edge hash + color)
python embed.py

# 4. Cluster and visualize
python cluster.py

# 5. Compare against perceptual hash baseline
python analyze.py
```

Or run everything at once:
```bash
./run_all.sh 300
```

Output lands in `output/`:
- `cluster_grid_*.png` — thumbnail grids per campaign
- `umap_plot.png` — 2D scatter colored by cluster
- `analysis.json` — cluster stats + phash comparison

---

## Requirements

- Python 3.10+
- ~4GB disk (DINOv2 model weights + screenshots)
- CPU is fine (~6 min for 291 screenshots); GPU 10× faster
- `tesseract` installed (`brew install tesseract` / `apt install tesseract-ocr`)

---

## File overview

| File | Purpose |
|------|---------|
| `collect.py` | Pull screenshots from urlscan.io public API |
| `embed.py` | 5-layer feature extraction → composite vectors |
| `cluster.py` | UMAP + HDBSCAN clustering + thumbnail grids |
| `analyze.py` | Cluster stats + perceptual hash comparison |
| `data/clusters.json` | Cluster assignments from the Apr 2026 run |
| `data/metadata.jsonl` | Scan metadata (domain, URL, timestamps) |
| `output/analysis.json` | Full stats: intra-sim, pair comparison, phash baseline |

---

## Ablation results

| Removed layer | Clusters | ARI vs composite |
|---|---|---|
| None (full composite) | 12 | 1.000 |
| color_palette | 9 | 0.885 |
| form_score | 12 | 0.745 |
| full_page (DINOv2) | 7 | 0.574 |
| layout_hash | 8 | 0.497 |
| text_embed | 19 | 0.447 |

Text is the dominant single signal; color palette is the least critical.

---

## What's not in this POC

- **Logo / brand detection** (SigLIP + YOLO-World) — deferred; would enable "PayPal impersonation" auto-labeling
- **Redirect chain attribution** — connecting ad creatives to landing pages
- **Scale beyond 50k** — FAISS ANN needed above that threshold

---

## Data source

Screenshots pulled from [urlscan.io](https://urlscan.io) public API (`task.tags:phishing`). No API key required for the free tier. All 291 screenshots are publicly accessible at `https://urlscan.io/screenshots/{scan_id}.png`.

---

Built by [Mixpeek](https://mixpeek.com) — multimodal embedding infrastructure.

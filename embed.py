"""
embed.py — Multi-layer feature extraction for phishing screenshots.

Layers:
  - full_page:     DINOv2-base embedding (768,)
  - color_palette: K-means k=5 on RGB, sorted centroids (15,)
  - layout_hash:   Canny edges → 32x32 → flatten (1024,)
  - text_embed:    EasyOCR + all-MiniLM-L6-v2 (384,)
  - form_score:    Contour-based form region count (1,)

Composite = weighted concat of unit-normed layers.

Usage:
    python embed.py
    python embed.py --max 50
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import pytesseract
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
METADATA_FILE = DATA_DIR / "metadata.jsonl"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# Layer weights (must sum to 1.0)
WEIGHTS = {
    "full_page": 0.35,
    "text_embed": 0.30,
    "layout_hash": 0.20,
    "color_palette": 0.10,
    "form_score": 0.05,
}

DINO_MODEL_NAME = "facebook/dinov2-base"
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"


def load_models():
    print("Loading DINOv2...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL_NAME)
    dino = AutoModel.from_pretrained(DINO_MODEL_NAME).to(device)
    dino.eval()

    print("Loading sentence-transformers...")
    text_model = SentenceTransformer(TEXT_MODEL_NAME)

    return processor, dino, text_model, device


def extract_full_page(image: Image.Image, processor, model, device) -> np.ndarray:
    """DINOv2 CLS token embedding. Shape: (768,)"""
    img_rgb = image.convert("RGB").resize((224, 224))
    inputs = processor(images=img_rgb, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        # CLS token
        embedding = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()

    return embedding.astype(np.float32)


def extract_color_palette(image: Image.Image, k: int = 5) -> np.ndarray:
    """K-means color palette. Shape: (15,) — 5 centroids × 3 RGB channels, sorted by frequency, normalized 0-1."""
    img = image.convert("RGB").resize((100, 100))
    pixels = np.array(img).reshape(-1, 3).astype(np.float32) / 255.0

    # Subsample for speed
    if len(pixels) > 5000:
        idx = np.random.choice(len(pixels), 5000, replace=False)
        pixels = pixels[idx]

    kmeans = KMeans(n_clusters=k, n_init=3, max_iter=50, random_state=42)
    labels = kmeans.fit_predict(pixels)
    centroids = kmeans.cluster_centers_  # (k, 3)

    # Sort by frequency (most common color first)
    counts = np.bincount(labels, minlength=k)
    order = np.argsort(-counts)
    sorted_centroids = centroids[order].flatten()  # (15,)

    return sorted_centroids.astype(np.float32)


def extract_layout_hash(image: Image.Image) -> np.ndarray:
    """Canny edge detection → 32x32 → flatten. Shape: (1024,)"""
    # Convert to grayscale numpy array
    gray = np.array(image.convert("L"))
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    # Resize to 32x32
    edges_small = cv2.resize(edges, (32, 32), interpolation=cv2.INTER_AREA)
    layout = (edges_small / 255.0).flatten().astype(np.float32)
    return layout


def extract_text_embed(image: Image.Image, text_model) -> np.ndarray:
    """pytesseract OCR + sentence-transformers. Shape: (384,)"""
    try:
        text = pytesseract.image_to_string(image.convert("RGB")).strip()
    except Exception:
        text = ""

    if not text:
        return np.zeros(384, dtype=np.float32)

    embedding = text_model.encode(text, show_progress_bar=False)
    return embedding.astype(np.float32)


def extract_form_score(image: Image.Image) -> np.ndarray:
    """Count form-like rectangular regions via contour detection. Shape: (1,)"""
    gray = np.array(image.convert("L"))
    edges = cv2.Canny(gray, threshold1=30, threshold2=100)
    # Dilate slightly to connect nearby edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray.shape
    img_area = h * w
    form_count = 0

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < 0.005 * img_area or area > 0.5 * img_area:
            continue
        aspect = cw / (ch + 1e-6)
        # Form inputs tend to be wide rectangles (aspect > 2) with moderate height
        if 2.0 < aspect < 20.0 and ch > 10:
            form_count += 1

    # Normalize to [0, 1] — cap at 20 form elements
    score = min(form_count / 20.0, 1.0)
    return np.array([score], dtype=np.float32)


def unit_norm(vec: np.ndarray) -> np.ndarray:
    """Normalize vector to unit norm. Returns zero vector if norm is zero."""
    n = np.linalg.norm(vec)
    if n < 1e-10:
        return vec
    return vec / n


def build_composite(layers: dict) -> np.ndarray:
    """Weighted concatenation of unit-normed layers."""
    parts = []
    for name, weight in WEIGHTS.items():
        vec = unit_norm(layers[name])
        parts.append(vec * weight)
    return np.concatenate(parts).astype(np.float32)


def load_metadata(max_items: int = None) -> list:
    records = []
    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"{METADATA_FILE} not found. Run collect.py first.")

    with open(METADATA_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("screenshot_path") and Path(rec["screenshot_path"]).exists():
                    records.append(rec)
            except json.JSONDecodeError:
                pass

            if max_items and len(records) >= max_items:
                break

    return records


def embed_all(max_items: int = None):
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    records = load_metadata(max_items)
    print(f"Found {len(records)} screenshots to embed.")

    if not records:
        print("No screenshots found. Run collect.py first.")
        return

    processor, dino, text_model, device = load_models()

    composites = []
    scan_ids = []

    for rec in tqdm(records, desc="Embedding"):
        scan_id = rec["scan_id"]
        npz_path = EMBEDDINGS_DIR / f"{scan_id}.npz"

        # Load cached if exists
        if npz_path.exists():
            data = np.load(npz_path)
            composites.append(data["composite"])
            scan_ids.append(scan_id)
            continue

        try:
            image = Image.open(rec["screenshot_path"])
        except Exception as e:
            tqdm.write(f"  Skipping {scan_id}: cannot open image ({e})")
            continue

        try:
            layers = {
                "full_page": extract_full_page(image, processor, dino, device),
                "color_palette": extract_color_palette(image),
                "layout_hash": extract_layout_hash(image),
                "text_embed": extract_text_embed(image, text_model),
                "form_score": extract_form_score(image),
            }
        except Exception as e:
            tqdm.write(f"  Skipping {scan_id}: extraction error ({e})")
            continue

        composite = build_composite(layers)

        np.savez_compressed(
            npz_path,
            full_page=layers["full_page"],
            color_palette=layers["color_palette"],
            layout_hash=layers["layout_hash"],
            text_embed=layers["text_embed"],
            form_score=layers["form_score"],
            composite=composite,
        )

        composites.append(composite)
        scan_ids.append(scan_id)

    if not composites:
        print("No embeddings produced.")
        return

    composite_matrix = np.stack(composites)  # (N, D)
    scan_ids_arr = np.array(scan_ids)

    np.save(EMBEDDINGS_DIR / "composite.npy", composite_matrix)
    np.save(EMBEDDINGS_DIR / "scan_ids.npy", scan_ids_arr)

    print(f"\nSaved {len(scan_ids)} embeddings.")
    print(f"  composite.npy shape: {composite_matrix.shape}")
    print(f"  composite_dim = {composite_matrix.shape[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract multi-layer embeddings from phishing screenshots")
    parser.add_argument("--max", type=int, default=None, help="Max screenshots to embed (default: all)")
    args = parser.parse_args()
    embed_all(max_items=args.max)

"""
collect.py — Download phishing screenshots from urlscan.io public API.

Usage:
    python collect.py --max 300
"""

import argparse
import json
import os
import time
from pathlib import Path

import requests
from tqdm import tqdm

DATA_DIR = Path("data")
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
METADATA_FILE = DATA_DIR / "metadata.jsonl"

SEARCH_URL = "https://urlscan.io/api/v1/search/"
SCREENSHOT_URL = "https://urlscan.io/screenshots/{scan_id}.png"

HEADERS = {
    "User-Agent": "phish-cluster-poc/1.0",
}


def search_phishing(size: int = 100, search_after: str = None) -> dict:
    params = {
        "q": "task.tags:phishing",
        "size": size,
    }
    if search_after:
        params["search_after"] = search_after

    resp = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=30)
    if resp.status_code == 429:
        raise RuntimeError("Rate limited by urlscan.io — try adding an API key in headers")
    resp.raise_for_status()
    return resp.json()


def download_screenshot(scan_id: str, dest: Path) -> bool:
    url = SCREENSHOT_URL.format(scan_id=scan_id)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code == 404:
            return False
        resp.raise_for_status()
        if not resp.content:
            return False
        dest.write_bytes(resp.content)
        return True
    except (requests.RequestException, OSError):
        return False


def parse_result(result: dict) -> dict:
    page = result.get("page", {})
    task = result.get("task", {})
    verdicts = result.get("verdicts", {})

    scan_id = result.get("_id", "")
    return {
        "scan_id": scan_id,
        "url": page.get("url", ""),
        "domain": page.get("domain", ""),
        "screenshot_path": str(SCREENSHOTS_DIR / f"{scan_id}.png"),
        "urlscan_tags": task.get("tags", []),
        "verdicts": {
            "overall": verdicts.get("overall", {}).get("malicious", False),
            "urlscan": verdicts.get("urlscan", {}).get("malicious", False),
        },
        "task_time": task.get("time", ""),
    }


def load_existing_ids() -> set:
    if not METADATA_FILE.exists():
        return set()
    ids = set()
    with open(METADATA_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    ids.add(json.loads(line)["scan_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return ids


def collect(max_results: int = 300):
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    existing_ids = load_existing_ids()
    print(f"Found {len(existing_ids)} already collected scans.")

    collected = 0
    search_after = None
    page_size = min(100, max_results)

    pbar = tqdm(total=max_results, desc="Collecting")

    with open(METADATA_FILE, "a") as meta_f:
        while collected < max_results:
            try:
                data = search_phishing(size=page_size, search_after=search_after)
            except RuntimeError as e:
                print(f"\nError: {e}")
                break
            except requests.RequestException as e:
                print(f"\nSearch request failed: {e}")
                break

            results = data.get("results", [])
            if not results:
                print("\nNo more results from urlscan.")
                break

            for result in results:
                if collected >= max_results:
                    break

                meta = parse_result(result)
                scan_id = meta["scan_id"]

                if scan_id in existing_ids:
                    continue

                dest = Path(meta["screenshot_path"])
                ok = download_screenshot(scan_id, dest)
                if not ok:
                    # Still record metadata even if screenshot missing
                    meta["screenshot_path"] = None

                meta_f.write(json.dumps(meta) + "\n")
                meta_f.flush()
                existing_ids.add(scan_id)
                collected += 1
                pbar.update(1)

                time.sleep(1.0)  # Respect rate limits

            # Pagination: use sort value from last result
            if results:
                last = results[-1]
                sort_val = last.get("sort")
                if sort_val:
                    search_after = ",".join(str(v) for v in sort_val)
                else:
                    break
            else:
                break

            if len(results) < page_size:
                print("\nReached end of available results.")
                break

    pbar.close()
    print(f"\nCollected {collected} new scans. Metadata at {METADATA_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect phishing screenshots from urlscan.io")
    parser.add_argument("--max", type=int, default=300, help="Max number of screenshots to collect")
    args = parser.parse_args()
    collect(max_results=args.max)

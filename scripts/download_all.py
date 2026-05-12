"""Download full SEN1Floods11 HandLabeled split from public GCS bucket.
Downloads S2Hand (13-ch Sentinel-2), S1Hand (2-ch SAR), LabelHand (1-ch mask).
446 tiles × 3 types = 1338 files, ~14 GB total.
"""
import os
import sys
import time
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

ROOT = Path(r"C:\Users\Samer\Desktop\Dataset\sen1floods11_s2")
BASE = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled"
BUCKET_LIST = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o?prefix=v1.1/data/flood_events/HandLabeled"

parser = argparse.ArgumentParser()
parser.add_argument("--types", default="S2Hand,S1Hand,LabelHand", help="Comma list of types to download")
parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
parser.add_argument("--workers", type=int, default=16)
args = parser.parse_args()

session = requests.Session()

def list_tiles(tile_type):
    """List all blobs under the given type folder via GCS JSON API."""
    names = []
    page_token = None
    while True:
        url = f"{BUCKET_LIST}/{tile_type}/&maxResults=1000"
        if page_token:
            url += f"&pageToken={page_token}"
        r = session.get(url, timeout=30)
        r.raise_for_status()
        data = r.json()
        for item in data.get("items", []):
            names.append(item["name"].split("/")[-1])
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return sorted(names)

def download_one(tile_type, fname):
    dst_dir = ROOT / tile_type
    dst = dst_dir / fname
    if dst.exists() and dst.stat().st_size > 0 and not args.force:
        return fname, "skip", dst.stat().st_size
    url = f"{BASE}/{tile_type}/{fname}"
    try:
        r = session.get(url, timeout=120, stream=True)
        if r.status_code != 200:
            return fname, f"http_{r.status_code}", 0
        tmp = dst.with_suffix(dst.suffix + ".part")
        total = 0
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
                total += len(chunk)
        tmp.replace(dst)
        return fname, "ok", total
    except Exception as e:
        return fname, f"err:{type(e).__name__}:{e}", 0

for tile_type in args.types.split(","):
    tile_type = tile_type.strip()
    dst_dir = ROOT / tile_type
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {tile_type} ===", flush=True)
    print(f"Listing bucket contents...", flush=True)
    names = list_tiles(tile_type)
    print(f"  {len(names)} files in bucket", flush=True)

    t0 = time.time()
    done = 0
    ok = 0
    skip = 0
    bytes_total = 0
    failed = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_one, tile_type, n) for n in names]
        for f in as_completed(futs):
            fname, status, size = f.result()
            done += 1
            if status == "ok":
                ok += 1
                bytes_total += size
            elif status == "skip":
                skip += 1
                bytes_total += size
            else:
                failed.append((fname, status))
            if done % 25 == 0 or done == len(names):
                elapsed = time.time() - t0
                mb = bytes_total / 1e6
                rate = mb / max(elapsed, 0.01)
                print(f"  [{done}/{len(names)}] ok={ok} skip={skip} fail={len(failed)} {mb:.0f} MB {rate:.1f} MB/s {elapsed:.0f}s", flush=True)

    elapsed = time.time() - t0
    print(f"{tile_type} done in {elapsed:.0f}s: {ok} new, {skip} already existed, {len(failed)} failed, {bytes_total/1e6:.0f} MB", flush=True)
    if failed:
        print(f"  first failures:", flush=True)
        for fname, status in failed[:5]:
            print(f"    {fname}: {status}", flush=True)

print("\nAll downloads complete.", flush=True)

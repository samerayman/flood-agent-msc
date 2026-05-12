"""Download SEN1Floods11 S1Hand tiles from public GCS bucket.
Uses the list of S2 tile IDs already on disk to derive S1 filenames.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

S2_DIR = Path(r"C:\Users\Samer\Desktop\Dataset\sen1floods11_s2\S2Hand")
S1_DIR = Path(r"C:\Users\Samer\Desktop\Dataset\sen1floods11_s2\S1Hand")
BASE_URL = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand"

S1_DIR.mkdir(parents=True, exist_ok=True)

tile_ids = []
for f in sorted(S2_DIR.glob("*_S2Hand.tif")):
    tile_ids.append(f.stem.replace("_S2Hand", ""))

print(f"Found {len(tile_ids)} S2 tiles — deriving S1 filenames", flush=True)

session = requests.Session()

def download_one(tile_id):
    fname = f"{tile_id}_S1Hand.tif"
    dst = S1_DIR / fname
    if dst.exists() and dst.stat().st_size > 0:
        return tile_id, "skip", dst.stat().st_size
    url = f"{BASE_URL}/{fname}"
    try:
        r = session.get(url, timeout=60, stream=True)
        if r.status_code != 200:
            return tile_id, f"http_{r.status_code}", 0
        tmp = dst.with_suffix(".tif.part")
        total = 0
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
                total += len(chunk)
        tmp.rename(dst)
        return tile_id, "ok", total
    except Exception as e:
        return tile_id, f"err:{e}", 0

t0 = time.time()
done = 0
ok = 0
bytes_total = 0
failed = []

with ThreadPoolExecutor(max_workers=16) as pool:
    futures = [pool.submit(download_one, tid) for tid in tile_ids]
    for f in as_completed(futures):
        tid, status, size = f.result()
        done += 1
        if status in ("ok", "skip"):
            ok += 1
            bytes_total += size
        else:
            failed.append((tid, status))
        if done % 20 == 0 or done == len(tile_ids):
            elapsed = time.time() - t0
            mb = bytes_total / 1e6
            rate = mb / max(elapsed, 0.01)
            print(f"  [{done}/{len(tile_ids)}] {ok} ok, {len(failed)} fail, {mb:.0f} MB, {rate:.1f} MB/s, {elapsed:.0f}s", flush=True)

elapsed = time.time() - t0
print(f"\nDone in {elapsed:.0f}s. {ok}/{len(tile_ids)} tiles, {bytes_total/1e6:.0f} MB total.", flush=True)
if failed:
    print(f"Failures ({len(failed)}):", flush=True)
    for tid, status in failed[:10]:
        print(f"  {tid}: {status}", flush=True)

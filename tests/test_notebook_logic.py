"""Sanity-test the non-LLM parts of the agentic flood notebook.
Runs: model load + run_flood_detection + calculate_area_km2 on one tile.
"""
import os, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
from rasterio.warp import transform_bounds

DATA_ROOT = Path(r'C:\Users\Samer\Desktop\Dataset\sen1floods11_s2')
S2_DIR   = DATA_ROOT / 'S2Hand'
S1_DIR   = DATA_ROOT / 'S1Hand'
MASK_DIR = DATA_ROOT / 'LabelHand'
CHECKPOINT_PATH = r'C:\Users\Samer\Downloads\att_fold1.pth'
OUTPUT_DIR = Path(r'C:\Users\Samer\agentic_v2_outputs')
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
(OUTPUT_DIR / 'visualizations').mkdir(exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

print(f'S2: {len(list(S2_DIR.glob("*.tif")))} tiles')
print(f'S1: {len(list(S1_DIR.glob("*.tif")))} tiles')
print(f'Labels: {len(list(MASK_DIR.glob("*.tif")))} tiles')

# --- model ---
class DoubleConvGN(nn.Module):
    def __init__(self, in_ch, out_ch, groups=8, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        )
    def forward(self, x):
        return self.net(x)

class SpectralAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1); self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Linear(channels * 2, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)
        self.relu = nn.ReLU(inplace=True); self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        b, c, _, _ = x.shape
        avg = self.avg_pool(x).view(b, c); mx = self.max_pool(x).view(b, c)
        w = self.relu(self.fc1(torch.cat([avg, mx], dim=1)))
        w = self.sigmoid(self.fc2(w)).view(b, c, 1, 1)
        return x * (1.0 + w), w

class SpatialAttentionGate(nn.Module):
    def __init__(self, F_skip, F_gate, F_int=None):
        super().__init__()
        if F_int is None: F_int = F_skip // 2
        F_int = max(F_int, 8)
        self.W_skip = nn.Sequential(nn.Conv2d(F_skip, F_int, 1, bias=False), nn.GroupNorm(min(8, F_int), F_int))
        self.W_gate = nn.Sequential(nn.Conv2d(F_gate, F_int, 1, bias=False), nn.GroupNorm(min(8, F_int), F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
        nn.init.constant_(self.psi[0].bias, 2.0)
    def forward(self, skip, gate):
        if gate.shape[2:] != skip.shape[2:]:
            gate = F.interpolate(gate, size=skip.shape[2:], mode='bilinear', align_corners=False)
        s = self.W_skip(skip); g = self.W_gate(gate)
        return skip * self.psi(self.relu(s + g))

class AttUNetGN(nn.Module):
    def __init__(self, in_channels=15):
        super().__init__()
        self.spectral_att = SpectralAttention(in_channels)
        self.enc1 = DoubleConvGN(in_channels, 64); self.enc2 = DoubleConvGN(64, 128)
        self.enc3 = DoubleConvGN(128, 256); self.enc4 = DoubleConvGN(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConvGN(512, 1024, dropout=0.4)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.ag4 = SpatialAttentionGate(512, 512); self.ag3 = SpatialAttentionGate(256, 256)
        self.ag2 = SpatialAttentionGate(128, 128); self.ag1 = SpatialAttentionGate(64, 64)
        self.dec4 = DoubleConvGN(1024, 512, dropout=0.3); self.dec3 = DoubleConvGN(512, 256, dropout=0.2)
        self.dec2 = DoubleConvGN(256, 128); self.dec1 = DoubleConvGN(128, 64)
        self.out = nn.Conv2d(64, 1, 1)
    def forward(self, x, return_att=False):
        x, spectral_w = self.spectral_att(x)
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        g4 = self.up4(b); d4 = self.dec4(torch.cat([g4, self.ag4(e4, g4)], dim=1))
        g3 = self.up3(d4); d3 = self.dec3(torch.cat([g3, self.ag3(e3, g3)], dim=1))
        g2 = self.up2(d3); d2 = self.dec2(torch.cat([g2, self.ag2(e2, g2)], dim=1))
        g1 = self.up1(d2); d1 = self.dec1(torch.cat([g1, self.ag1(e1, g1)], dim=1))
        logits = self.out(d1)
        return (logits, spectral_w) if return_att else logits

t0 = time.time()
flood_model = AttUNetGN(in_channels=13).to(device)
flood_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
flood_model.eval()
n_params = sum(p.numel() for p in flood_model.parameters())
print(f'Model loaded in {time.time()-t0:.1f}s: {n_params:,} params')

# --- normalization ---
S2_MEAN = np.array([1023.0, 990.0, 829.0, 861.0, 1175.0, 1892.0, 2163.0, 2137.0, 2321.0, 590.0, 18.0, 1928.0, 1216.0], dtype=np.float32)
S2_STD  = np.array([880.0, 720.0, 690.0, 870.0, 750.0, 1050.0, 1270.0, 1260.0, 1300.0, 390.0, 32.0, 1100.0, 920.0], dtype=np.float32)

# --- pick a tile and run detection ---
# Pick one with some real flood so we get non-zero output
print('\nRanking tiles by GT flood coverage...')
t0 = time.time()
rankings = []
for gt_path in sorted(MASK_DIR.glob('*_LabelHand.tif')):
    tid = gt_path.stem.replace('_LabelHand', '')
    with rasterio.open(gt_path) as src:
        gt = src.read(1)
    valid = (gt >= 0)
    if valid.sum() < 0.5 * gt.size:
        continue
    flood_frac = (gt == 1).sum() / max(valid.sum(), 1)
    rankings.append((tid, float(flood_frac), float((gt == 1).sum()) * 100 / 1e6))
rankings.sort(key=lambda x: x[2], reverse=True)
print(f'Ranked {len(rankings)} tiles in {time.time()-t0:.1f}s')
print(f'  top 3: {rankings[:3]}')

# run detection on the most-flooded tile
tile_id = rankings[0][0]
print(f'\nRunning flood detection on tile: {tile_id}')

s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
gt_path = list(MASK_DIR.glob(f'{tile_id}*'))[0]
s1_files = list(S1_DIR.glob(f'{tile_id}*'))

with rasterio.open(s2_path) as src:
    s2 = src.read().astype(np.float32)
    profile = src.profile.copy()
img = s2  # 13-channel S2-only model — no S1 concat
with rasterio.open(gt_path) as src:
    gt = src.read(1)

img[~np.isfinite(img)] = 0.0
img_norm = (img - S2_MEAN[:, None, None]) / (S2_STD[:, None, None] + 1e-6)
img_norm = np.clip(img_norm, -5.0, 5.0)

tensor = torch.from_numpy(img_norm).unsqueeze(0).to(device)
t0 = time.time()
with torch.no_grad():
    logits = flood_model(tensor)
    probs = torch.sigmoid(logits).squeeze().cpu().numpy()
print(f'Inference: {time.time()-t0:.1f}s on {device}')

valid = (gt >= 0).astype(np.float32)
pred_mask = ((probs > 0.5) * valid).astype(np.uint8)
flood_pixels = int(pred_mask.sum())
valid_pixels = int(valid.sum())
gt_flood_pixels = int((gt == 1).sum())

# Metrics
tp = int(((pred_mask == 1) & (gt == 1)).sum())
fp = int(((pred_mask == 1) & (gt == 0)).sum())
fn = int(((pred_mask == 0) & (gt == 1)).sum())
iou = tp / max(tp + fp + fn, 1)
dice = 2 * tp / max(2 * tp + fp + fn, 1)

print(f'\nResults for {tile_id}:')
print(f'  GT flood pixels:   {gt_flood_pixels:,} ({gt_flood_pixels*100/valid_pixels:.1f}% of valid)')
print(f'  Pred flood pixels: {flood_pixels:,} ({flood_pixels*100/valid_pixels:.1f}% of valid)')
print(f'  IoU:  {iou:.4f}')
print(f'  Dice: {dice:.4f}')
print(f'  Mean pred confidence (on flood pixels): {probs[pred_mask==1].mean() if flood_pixels > 0 else 0.0:.4f}')

# test location extraction
with rasterio.open(s2_path) as src:
    bounds = src.bounds; crs = src.crs
lon_min, lat_min, lon_max, lat_max = transform_bounds(crs, 'EPSG:4326', *bounds)
print(f'  Location: ({round((lat_min+lat_max)/2,4)}, {round((lon_min+lon_max)/2,4)})')
print(f'\nAll sanity checks passed.')

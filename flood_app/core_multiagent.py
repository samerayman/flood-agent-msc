"""Reusable flood-pipeline core: model, tools, agent. Import from app.py / scripts."""
import os, gc, json, math, time, random
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
from rasterio.warp import transform_bounds
import requests

# ---------------- Configuration ----------------
DATA_ROOT = Path(os.environ.get('FLOOD_DATA_ROOT', r'C:\Users\Samer\Desktop\Dataset\sen1floods11_s2'))
S2_DIR   = DATA_ROOT / 'S2Hand'
S1_DIR   = DATA_ROOT / 'S1Hand'
MASK_DIR = DATA_ROOT / 'LabelHand'
CHECKPOINT_PATH = os.environ.get('FLOOD_CHECKPOINT', r'C:\Users\Samer\Downloads\att_fold1.pth')
OUTPUT_DIR = Path(os.environ.get('FLOOD_OUTPUT_DIR', r'C:\Users\Samer\agentic_v2_outputs'))
UPLOAD_DIR = OUTPUT_DIR / 'uploads'
for sub in ['maps', 'dashboards', 'visualizations', 'reports', 'uploads']:
    (OUTPUT_DIR / sub).mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OLLAMA_MODEL = os.environ.get('FLOOD_OLLAMA_MODEL', 'qwen2.5:7b')

S2_MEAN = np.array([1023.0, 990.0, 829.0, 861.0, 1175.0, 1892.0, 2163.0, 2137.0, 2321.0, 590.0, 18.0, 1928.0, 1216.0], dtype=np.float32)
S2_STD  = np.array([880.0, 720.0, 690.0, 870.0, 750.0, 1050.0, 1270.0, 1260.0, 1300.0, 390.0, 32.0, 1100.0, 920.0], dtype=np.float32)

FLOOD_EVENTS = {
    'Bolivia': {'event': 'Bolivia Flooding', 'date': 'February-March 2018', 'description': "Severe flooding along Bolivia's Mamore and Beni rivers."},
    'Ghana': {'event': 'Ghana Floods', 'date': 'September 2017', 'description': 'Seasonal flooding in northern Ghana.'},
    'India': {'event': 'India Monsoon Floods', 'date': 'July-August 2018', 'description': 'Kerala experienced its worst flooding in nearly a century.'},
    'Mekong': {'event': 'Mekong Delta Flooding', 'date': 'July-October 2018', 'description': 'Record water levels along Mekong River.'},
    'Myanmar': {'event': 'Myanmar Floods', 'date': 'July-August 2018', 'description': 'Monsoon flooding displaced 150,000+ people.'},
    'Nigeria': {'event': 'Nigeria Floods', 'date': 'September 2018', 'description': 'Niger and Benue river flooding.'},
    'Pakistan': {'event': 'Pakistan Monsoon Floods', 'date': 'July-September 2018', 'description': 'Widespread monsoon flooding.'},
    'Paraguay': {'event': 'Paraguay River Floods', 'date': 'January 2018', 'description': 'River flooding along the Paraguay River.'},
    'Somalia': {'event': 'Somalia Floods', 'date': 'April-May 2018', 'description': 'Flash floods from heavy rains.'},
    'Spain': {'event': 'Spain Flash Floods', 'date': 'September 2019', 'description': 'Mediterranean torrential rains.'},
    'Sri_Lanka': {'event': 'Sri Lanka Floods', 'date': 'May 2017', 'description': 'Southwest monsoon flooding and landslides.'},
    'USA': {'event': 'Hurricane Florence / US Flooding', 'date': 'September 2018', 'description': 'Hurricane Florence catastrophic flooding.'},
}

# ---------------- Model ----------------
class DoubleConvGN(nn.Module):
    def __init__(self, in_ch, out_ch, groups=8, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity())
    def forward(self, x): return self.net(x)

class SpectralAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        h = max(channels // 2, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1); self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Linear(channels * 2, h, bias=False); self.fc2 = nn.Linear(h, channels, bias=False)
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
        F_int = max(F_int or F_skip // 2, 8)
        self.W_skip = nn.Sequential(nn.Conv2d(F_skip, F_int, 1, bias=False), nn.GroupNorm(min(8, F_int), F_int))
        self.W_gate = nn.Sequential(nn.Conv2d(F_gate, F_int, 1, bias=False), nn.GroupNorm(min(8, F_int), F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True); nn.init.constant_(self.psi[0].bias, 2.0)
    def forward(self, skip, gate):
        if gate.shape[2:] != skip.shape[2:]:
            gate = F.interpolate(gate, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return skip * self.psi(self.relu(self.W_skip(skip) + self.W_gate(gate)))

class AttUNetGN(nn.Module):
    def __init__(self, in_channels=13):
        super().__init__()
        self.spectral_att = SpectralAttention(in_channels)
        self.enc1 = DoubleConvGN(in_channels, 64); self.enc2 = DoubleConvGN(64, 128)
        self.enc3 = DoubleConvGN(128, 256); self.enc4 = DoubleConvGN(256, 512)
        self.pool = nn.MaxPool2d(2); self.bottleneck = DoubleConvGN(512, 1024, dropout=0.4)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2); self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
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

_MODEL = None
def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = AttUNetGN(in_channels=13).to(DEVICE)
        _MODEL.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
        _MODEL.eval()
    return _MODEL

# ---------------- Tile resolution (handles both dataset tiles and user uploads) ----------------
def resolve_tile_paths(tile_id):
    """Return (s2_path, mask_path, is_upload).
    Dataset takes precedence over uploads — a tile ID matching a dataset file always resolves
    to the dataset, even if an upload folder with the same name exists. Only tile IDs not in the
    dataset are looked up in UPLOAD_DIR.
    """
    try:
        hits = list(S2_DIR.glob(f'{tile_id}*'))
        if hits:
            s2 = hits[0]
            mask_hits = list(MASK_DIR.glob(f'{tile_id}*')) if MASK_DIR.exists() else []
            mask = mask_hits[0] if mask_hits else None
            return s2, mask, False
    except Exception:
        pass
    upload_dir = UPLOAD_DIR / tile_id
    if upload_dir.exists():
        s2_candidates = list(upload_dir.glob('*_S2*.tif')) + list(upload_dir.glob('*.tif'))
        s2 = s2_candidates[0] if s2_candidates else None
        mask_candidates = list(upload_dir.glob('*_Label*.tif')) + list(upload_dir.glob('*_mask*.tif'))
        mask = mask_candidates[0] if mask_candidates else None
        return s2, mask, True
    return None, None, False

# ---------------- Tools ----------------
def run_flood_detection(tile_id):
    s2_path, gt_path, _ = resolve_tile_paths(tile_id)
    if s2_path is None:
        return {'error': f'Tile {tile_id} not found'}
    with rasterio.open(s2_path) as src:
        s2 = src.read().astype(np.float32); profile = src.profile.copy()
    if s2.shape[0] < 13:
        return {'error': f'Expected >=13 channels, got {s2.shape[0]}. Pad or upload a valid S2 GeoTIFF.'}
    img = s2[:13]
    img[~np.isfinite(img)] = 0.0
    if gt_path is not None:
        with rasterio.open(gt_path) as src:
            gt = src.read(1)
    else:
        gt = np.zeros(img.shape[1:], dtype=np.int16)  # no GT → all valid, no flood
    img_norm = np.clip((img - S2_MEAN[:, None, None]) / (S2_STD[:, None, None] + 1e-6), -5.0, 5.0)
    tensor = torch.from_numpy(img_norm).unsqueeze(0).to(DEVICE)
    model = get_model()
    with torch.no_grad():
        probs = torch.sigmoid(model(tensor)).squeeze().cpu().numpy()
    valid = (gt >= 0).astype(np.float32)
    pred_mask = ((probs > 0.5) * valid).astype(np.uint8)
    mask_path = str(OUTPUT_DIR / 'visualizations' / f'{tile_id}_PREDICTED.tif')
    profile.update(count=1, dtype='uint8')
    with rasterio.open(mask_path, 'w', **profile) as dst:
        dst.write(pred_mask[np.newaxis])
    # Save probability as float for uncertainty viz later
    prob_path = str(OUTPUT_DIR / 'visualizations' / f'{tile_id}_PROBS.npy')
    np.save(prob_path, probs)
    fpx = int(pred_mask.sum()); vpx = int(valid.sum()); tpx = int(pred_mask.size)
    conf = float(probs[pred_mask == 1].mean()) if fpx > 0 else 0.0
    return {
        'tile_id': tile_id, 'mask_path': mask_path, 'prob_path': prob_path,
        'flood_pixels': fpx, 'valid_pixels': vpx, 'total_pixels': tpx,
        'valid_fraction': round(vpx / tpx, 4),
        'flood_fraction': round(fpx / max(vpx, 1), 4),
        'mean_confidence': round(conf, 4),
    }

def calculate_area_km2(mask_path):
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
    fpx = int((mask == 1).sum())
    return {'area_km2': round(fpx * 100 / 1_000_000, 2), 'flood_pixels': fpx}

def get_tile_location(tile_id):
    s2_path, _, _ = resolve_tile_paths(tile_id)
    if s2_path is None:
        return {'error': f'Tile {tile_id} not found'}
    with rasterio.open(s2_path) as src:
        bounds = src.bounds; crs = src.crs
    try:
        lon_min, lat_min, lon_max, lat_max = transform_bounds(crs, 'EPSG:4326', *bounds)
    except Exception:
        lon_min, lat_min, lon_max, lat_max = bounds.left, bounds.bottom, bounds.right, bounds.top
    return {
        'region': tile_id.split('_')[0],
        'bbox_latlon': [round(lat_min, 4), round(lon_min, 4), round(lat_max, 4), round(lon_max, 4)],
        'bbox': [round(lat_min, 4), round(lon_min, 4), round(lat_max, 4), round(lon_max, 4)],
        'center_lat': round((lat_min + lat_max) / 2, 4),
        'center_lon': round((lon_min + lon_max) / 2, 4),
    }

def find_populated_places(bbox):
    lat_min, lon_min, lat_max, lon_max = bbox
    q = f'[out:json][timeout:10];(node["place"~"city|town|village"]({lat_min},{lon_min},{lat_max},{lon_max}););out body 15;'
    try:
        r = requests.post('https://overpass-api.de/api/interpreter', data={'data': q}, timeout=15)
        d = r.json()
        places = [{
            'name': el.get('tags', {}).get('name', 'Unknown'),
            'type': el.get('tags', {}).get('place', ''),
            'population': el.get('tags', {}).get('population', 'N/A'),
            'lat': round(el.get('lat', 0), 4),
            'lon': round(el.get('lon', 0), 4),
        } for el in d.get('elements', [])[:15]]
        return {'place_count': len(places), 'places': places}
    except Exception as e:
        return {'place_count': 0, 'places': [], 'error': str(e)}

def estimate_severity(area_km2, place_count, mean_confidence):
    if   area_km2 < 0.1:  a = 0
    elif area_km2 < 0.5:  a = 1
    elif area_km2 < 1.0:  a = 2
    elif area_km2 < 2.5:  a = 3
    elif area_km2 < 5.0:  a = 4
    elif area_km2 < 10.0: a = 5
    elif area_km2 < 20.0: a = 6
    else:                 a = 7
    if   place_count == 0: p = 0
    elif place_count == 1: p = 1
    elif place_count <= 3: p = 2
    elif place_count <= 7: p = 3
    else:                  p = 4
    c = 2 if mean_confidence < 0.5 else 1 if mean_confidence < 0.7 else 0
    s = max(1, min(10, a + p - c))
    level = 'LOW' if s <= 2 else 'MODERATE' if s <= 5 else 'HIGH' if s <= 8 else 'CRITICAL'
    return {'severity_score': s, 'severity_level': level,
            'breakdown': {'area': a, 'population': p, 'confidence_penalty': c}}

def get_event_context(region):
    info = FLOOD_EVENTS.get(region)
    if info:
        return {'status': 'found', 'region': region, **info}
    for k, v in FLOOD_EVENTS.items():
        kn = k.lower().replace('_', '').replace('-', '')
        rn = region.lower().replace('_', '').replace('-', '')
        if kn in rn or rn in kn:
            return {'status': 'found', 'region': k, **v}
    return {'status': 'not_found', 'region': region, 'message': 'No historical metadata'}

def visualize_flood_overlay(tile_id):
    """Generate the 3-panel (RGB+overlay / GT / Prediction) PNG. Called by the app after detection.
    - Panel 1 (RGB): always shown with flood overlay.
    - Panel 2 (GT): shown if GT is present and has labeled pixels; otherwise a graceful 'no GT' placeholder.
    - Panel 3 (Pred): independent of GT — shows predicted flood vs land for the whole tile.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    s2_path, gt_path, is_upload = resolve_tile_paths(tile_id)
    if s2_path is None:
        return {'error': f'Tile {tile_id} not found'}
    pred_path = OUTPUT_DIR / 'visualizations' / f'{tile_id}_PREDICTED.tif'
    if not pred_path.exists():
        return {'error': 'Run flood detection first'}
    with rasterio.open(s2_path) as src:
        s2 = src.read().astype(np.float32)
    with rasterio.open(pred_path) as src:
        pred = src.read(1)

    # Load GT if any labeled pixels; otherwise None
    gt = None
    if gt_path is not None:
        with rasterio.open(gt_path) as src:
            gt_raw = src.read(1)
        if (gt_raw >= 0).any():
            gt = gt_raw

    # RGB composite
    rgb = np.stack([s2[3], s2[2], s2[1]], axis=0)
    rgb[~np.isfinite(rgb)] = 0
    for i in range(3):
        p2, p98 = np.percentile(rgb[i][rgb[i] > 0], [2, 98]) if (rgb[i] > 0).any() else (0, 1)
        rgb[i] = np.clip((rgb[i] - p2) / (p98 - p2 + 1e-6), 0, 1)
    rgb = np.transpose(rgb, (1, 2, 0))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # ---- Panel 1: RGB + flood overlay ----
    axes[0].imshow(rgb)
    overlay = np.zeros((*pred.shape, 4))
    overlay[pred == 1] = [0, 0.4, 1.0, 0.45]
    axes[0].imshow(overlay)
    axes[0].set_title('RGB + Flood Overlay', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # ---- Panel 2: Ground Truth (or placeholder) ----
    if gt is None:
        axes[1].set_facecolor('#f8fafc')
        reason = 'No ground truth (uploaded tile)' if is_upload else 'No labeled pixels'
        axes[1].text(0.5, 0.5, reason, ha='center', va='center', transform=axes[1].transAxes,
                     fontsize=13, color='#94a3b8', style='italic')
        axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold', color='#94a3b8')
        axes[1].set_xticks([]); axes[1].set_yticks([])
        for spine in axes[1].spines.values():
            spine.set_edgecolor('#e2e8f0')
    else:
        gt_disp = np.full((*gt.shape, 3), 0.94)          # default background
        valid = (gt >= 0)
        gt_disp[(gt == 0) & valid] = [0.85, 0.88, 0.92]  # land
        gt_disp[gt == 1] = [0.1, 0.4, 0.9]               # flood
        gt_disp[~valid] = [0.82, 0.82, 0.82]             # no-data — light grey, not dark
        axes[1].imshow(gt_disp)
        axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[1].axis('off')

    # ---- Panel 3: Prediction (independent of GT validity) ----
    pd_disp = np.full((*pred.shape, 3), 0.94)
    pd_disp[pred == 0] = [0.85, 0.88, 0.92]
    pd_disp[pred == 1] = [0.1, 0.4, 0.9]
    axes[2].imshow(pd_disp)
    axes[2].set_title('Model Prediction', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    legend = [Patch(color=[0.1, 0.4, 0.9], label='Flood'),
              Patch(color=[0.85, 0.88, 0.92], label='Land / No-flood')]
    if gt is not None:
        legend.append(Patch(color=[0.82, 0.82, 0.82], label='No-data'))
    fig.legend(handles=legend, loc='lower center', ncol=len(legend), fontsize=11, frameon=True)
    fig.suptitle(f'Flood Detection — {tile_id}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    out = OUTPUT_DIR / 'visualizations' / f'{tile_id}_overlay.png'
    plt.savefig(str(out), dpi=110, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return {'path': str(out)}


def synthesize_briefing(tile_id, r):
    ei = r.get('event_info') or {}
    places = r.get('places', [])
    place_str = ', '.join(p['name'] for p in places[:5]) if places else 'No registered settlements within tile bounds'
    sev = r.get('severity_level', '?')
    urgency = {'LOW': 'routine monitoring', 'MODERATE': 'prompt situational awareness',
               'HIGH': 'active coordination with local authorities',
               'CRITICAL': 'immediate disaster response'}.get(sev, 'assessment')
    ctx_block = f"{ei.get('event', 'N/A')} ({ei.get('date', 'N/A')})\n{ei.get('description', '')}" if ei.get('status') == 'found' else 'No historical flood event metadata for this region.'
    return f"""FLOOD ASSESSMENT - {tile_id}

SITUATION OVERVIEW
Severity: {sev} ({r.get('severity_score', '?')}/10). {urgency.capitalize()} warranted.
Detected flooded area: {r.get('area_km2', '?')} km2 covering {r.get('flood_pct', '?')}% of the tile.
Model confidence on flooded pixels: {r.get('confidence', '?')}%.

LOCATION
Region: {r.get('region', 'Unknown')}
Center: ({r.get('center_lat', '?')}, {r.get('center_lon', '?')})
Bounding box: {r.get('bbox_latlon', '?')}

EXPOSURE
{place_str}

HISTORICAL CONTEXT
{ctx_block}

RECOMMENDED ACTIONS
- Coordinate with local disaster management authorities for ground verification of the flood extent.
- Prioritize reconnaissance along the boundary of the detected flood polygon.
- Assess downstream impact on populated areas outside the tile footprint.
- Monitor continuing precipitation and hydrological data for secondary flooding risk.
- Review assumptions: Sentinel-2 optical is cloud-sensitive; clouds may mask some extent.
"""

def assess_tile_quality(tile_id):
    """Cheap first-look: estimate cloud cover, no-data fraction. Lets the agent decide
    whether it's worth running the full pipeline or whether confidence should be flagged."""
    s2_path, _, _ = resolve_tile_paths(tile_id)
    if s2_path is None:
        return {'error': f'Tile {tile_id} not found'}
    with rasterio.open(s2_path) as src:
        s2 = src.read().astype(np.float32)
    if s2.shape[0] < 4:
        return {'error': 'Not enough bands for quality check'}
    rgb = s2[1:4]
    rgb[~np.isfinite(rgb)] = 0.0
    brightness = rgb.mean(axis=0)
    cloud_mask = brightness > 2500          # S2 surface-reflectance cloud heuristic
    nodata_mask = (s2[:4] == 0).all(axis=0)
    total = brightness.size
    cloud_frac = float(cloud_mask.mean())
    nodata_frac = float(nodata_mask.mean())
    usable_frac = max(0.0, 1.0 - cloud_frac - nodata_frac)
    if usable_frac > 0.7:
        quality = 'good'
    elif usable_frac > 0.4:
        quality = 'moderate'
    else:
        quality = 'poor'
    return {
        'cloud_fraction': round(cloud_frac, 3),
        'nodata_fraction': round(nodata_frac, 3),
        'usable_fraction': round(usable_frac, 3),
        'quality': quality,
        'recommendation': {
            'good': 'Proceed with full pipeline; confidence should be reliable.',
            'moderate': 'Proceed; mention cloud cover as a caveat in the briefing.',
            'poor': 'Significant cloud/no-data. Predictions may be unreliable; flag confidence as degraded.',
        }[quality],
    }


TOOLS = {
    'assess_tile_quality': assess_tile_quality,
    'run_flood_detection': run_flood_detection,
    'calculate_area_km2': calculate_area_km2,
    'get_tile_location': get_tile_location,
    'find_populated_places': find_populated_places,
    'estimate_severity': estimate_severity,
    'get_event_context': get_event_context,
}

TOOL_SCHEMAS = [
    {'type': 'function', 'function': {
        'name': 'assess_tile_quality',
        'description': 'Quick first-look at a tile: cloud fraction, no-data fraction, overall quality. Call this first to decide if full analysis is worthwhile.',
        'parameters': {'type': 'object', 'required': ['tile_id'],
                       'properties': {'tile_id': {'type': 'string'}}}}},
    {'type': 'function', 'function': {
        'name': 'run_flood_detection',
        'description': 'Run the flood-detection UNet on a tile. Returns mask path, pixel counts, confidence.',
        'parameters': {'type': 'object', 'required': ['tile_id'],
                       'properties': {'tile_id': {'type': 'string'}}}}},
    {'type': 'function', 'function': {
        'name': 'calculate_area_km2',
        'description': 'Convert a flood mask GeoTIFF to km2. Takes mask_path from run_flood_detection.',
        'parameters': {'type': 'object', 'required': ['mask_path'],
                       'properties': {'mask_path': {'type': 'string'}}}}},
    {'type': 'function', 'function': {
        'name': 'get_tile_location',
        'description': 'Get lat/lon bbox and center of a tile.',
        'parameters': {'type': 'object', 'required': ['tile_id'],
                       'properties': {'tile_id': {'type': 'string'}}}}},
    {'type': 'function', 'function': {
        'name': 'find_populated_places',
        'description': 'Find cities/towns/villages inside a bounding box via OpenStreetMap.',
        'parameters': {'type': 'object', 'required': ['bbox'],
                       'properties': {'bbox': {'type': 'array', 'items': {'type': 'number'},
                                               'description': '[lat_min, lon_min, lat_max, lon_max]'}}}}},
    {'type': 'function', 'function': {
        'name': 'estimate_severity',
        'description': 'Severity 1-10 from area, population count, and model confidence.',
        'parameters': {'type': 'object', 'required': ['area_km2', 'place_count', 'mean_confidence'],
                       'properties': {'area_km2': {'type': 'number'},
                                      'place_count': {'type': 'integer'},
                                      'mean_confidence': {'type': 'number'}}}}},
    {'type': 'function', 'function': {
        'name': 'get_event_context',
        'description': 'Look up historical flood event info for a region.',
        'parameters': {'type': 'object', 'required': ['region'],
                       'properties': {'region': {'type': 'string'}}}}},
]

# ---------------- Agent (Ollama native function calling) ----------------
SYSTEM_PROMPT = (
    'You are a flood-assessment assistant. Use the provided tools only when they are needed to answer. '
    'Do NOT call tools the user did not ask about. When you have enough information, reply in concise '
    'natural language.'
)

# ===================== MULTI-AGENT SPECIALISTS =====================
# Each specialist is an autonomous agent with its own mission, prompt, and tool subset.
# They all share the same underlying LLM (Qwen 2.5 7B via Ollama) but act independently.

SPECIALISTS = {
    'imagery': {
        'display_name': 'Imagery Specialist',
        'emoji': '🧠',
        'role': 'Analyzes satellite pixels: quality check + flood segmentation',
        'tools': ['assess_tile_quality', 'run_flood_detection'],
        'system_prompt': (
            "You are the IMAGERY SPECIALIST on a flood-assessment team.\n\n"
            "Your sole responsibility: analyze the Sentinel-2 tile pixels.\n"
            "Tools available:\n"
            "- assess_tile_quality(tile_id): cheap cloud/no-data check (~0.3s)\n"
            "- run_flood_detection(tile_id): runs the AttUNetGN model (~3s on CPU)\n\n"
            "Workflow:\n"
            "1. Call assess_tile_quality first.\n"
            "2. Always call run_flood_detection next.\n"
            "3. When done, reply with ONE sentence summarizing findings (quality + flood extent).\n"
            "Do NOT call other tools. Do NOT repeat calls."
        ),
    },
    'geography': {
        'display_name': 'Geography Specialist',
        'emoji': '🗺️',
        'role': 'Resolves location and finds exposed populated places',
        'tools': ['get_tile_location', 'find_populated_places'],
        'system_prompt': (
            "You are the GEOGRAPHY SPECIALIST on a flood-assessment team.\n\n"
            "Your sole responsibility: locate the tile and find nearby settlements.\n"
            "Tools available:\n"
            "- get_tile_location(tile_id): returns bbox + region from CRS\n"
            "- find_populated_places(bbox): queries OpenStreetMap\n\n"
            "Workflow:\n"
            "1. Call get_tile_location first.\n"
            "2. Then call find_populated_places using the returned bbox.\n"
            "3. When done, reply with ONE sentence: location + number of settlements found.\n"
            "Do NOT call other tools."
        ),
    },
    'historical': {
        'display_name': 'Historical Specialist',
        'emoji': '📜',
        'role': 'Matches the event to historical flood records',
        'tools': ['get_event_context'],
        'system_prompt': (
            "You are the HISTORICAL SPECIALIST on a flood-assessment team.\n\n"
            "Your sole responsibility: match the current event to historical flood records.\n"
            "Tools available:\n"
            "- get_event_context(region): lookup historical floods by region name\n\n"
            "Workflow:\n"
            "1. Call get_event_context with the region name from prior context.\n"
            "2. Reply with ONE sentence about any match (or 'no match found').\n"
            "Do NOT call other tools."
        ),
    },
    'narrative': {
        'display_name': 'Narrative Specialist',
        'emoji': '✍️',
        'role': 'Writes the final executive summary from collected findings',
        'tools': [],                       # writes text only, no tools
        'system_prompt': (
            "You are the NARRATIVE SPECIALIST on a flood-assessment team.\n\n"
            "Your job: write a concise executive summary from the findings collected by the other specialists.\n"
            "You do NOT have tools. Just write 2-3 sentences.\n"
            "Include: severity level, affected area (km²), any populated places at risk, historical context (if any).\n"
            "Be concrete. Use numbers. Stay under 80 words."
        ),
    },
}

# Metrics is a Python-only agent (no LLM) — area and severity are deterministic
METRICS_AGENT = {
    'display_name': 'Metrics Synthesizer',
    'emoji': '⚖️',
    'role': 'Computes area and severity score (deterministic)',
    'tools': ['calculate_area_km2', 'estimate_severity'],
    'system_prompt': None,                 # no LLM
}


def run_specialist(spec_name, tile_id, collected, max_turns=5):
    """Run a single specialist agent. Yields events:
      ('tool_call', fn, args, llm_latency)
      ('tool_result', fn, result, exec_time)
      ('final', summary_text)
      ('error', message)
    """
    import ollama
    spec = SPECIALISTS.get(spec_name)
    if spec is None:
        yield ('error', f'Unknown specialist: {spec_name}')
        return

    # Tool subset just for this specialist
    spec_schemas = [s for s in TOOL_SCHEMAS if s['function']['name'] in spec['tools']]

    # Build user prompt including context from earlier specialists
    context = {k: v for k, v in (collected or {}).items()
               if k not in ('detection', 'places', 'event_info', 'mask_path', 'prob_path')}
    context_str = f"\n\nContext so far: {json.dumps(context, default=str)[:400]}" if context else ''
    user_query = f"Tile ID: `{tile_id}`. Execute your role.{context_str}"

    messages = [
        {'role': 'system', 'content': spec['system_prompt']},
        {'role': 'user', 'content': user_query},
    ]

    for turn in range(1, max_turns + 1):
        t0 = time.time()
        kwargs = {'model': OLLAMA_MODEL, 'messages': messages,
                  'options': {'temperature': 0.1},
                  'keep_alive': '15m'}
        if spec_schemas:
            kwargs['tools'] = spec_schemas
        # Retry with exponential backoff — Ollama cold-starts can fail the first call
        resp = None
        last_err = None
        for attempt in range(3):
            try:
                resp = ollama.chat(**kwargs)
                break
            except Exception as e:
                last_err = e
                time.sleep(0.8 * (attempt + 1))
        if resp is None:
            yield ('error', f'Ollama error in {spec["display_name"]} (after 3 retries): {last_err}')
            return
        gen_t = time.time() - t0

        msg = resp['message']
        tool_calls = msg.get('tool_calls') or []

        if not tool_calls:
            answer = (msg.get('content') or '').strip()
            yield ('final', answer)
            return

        messages.append(msg)
        for tc in tool_calls:
            fn = tc['function']['name']
            raw = tc['function'].get('arguments', {})
            args = raw if isinstance(raw, dict) else json.loads(raw)
            yield ('tool_call', fn, args, gen_t)
            t1 = time.time()
            try:
                result = TOOLS[fn](**args)
            except Exception as ex:
                result = {'error': str(ex)}
            exec_t = time.time() - t1
            yield ('tool_result', fn, result, exec_t)
            messages.append({'role': 'tool', 'content': json.dumps(result)[:1500], 'tool_name': fn})

    yield ('error', f'{spec["display_name"]} exceeded max_turns ({max_turns})')

def run_agent_streaming(user_query, ollama_client=None, max_turns=10, on_event=None, system_prompt=None):
    """Generator yielding ('tool_call', ...), ('tool_result', ...), ('final', ...).
    system_prompt: override the default SYSTEM_PROMPT (use for specialized flows like tile analysis).
    """
    import ollama
    client = ollama_client or ollama
    messages = [
        {'role': 'system', 'content': system_prompt or SYSTEM_PROMPT},
        {'role': 'user', 'content': user_query},
    ]
    collected = {}
    yield ('start', user_query)
    for turn in range(1, max_turns + 1):
        t0 = time.time()
        try:
            resp = client.chat(model=OLLAMA_MODEL, messages=messages, tools=TOOL_SCHEMAS,
                               options={'temperature': 0.1}, keep_alive='15m')
        except Exception as e:
            yield ('error', f'Ollama error: {e}'); return
        gen = time.time() - t0
        msg = resp['message']
        tool_calls = msg.get('tool_calls') or []
        if not tool_calls:
            ans = (msg.get('content') or '').strip()
            yield ('final', ans, collected); return
        messages.append(msg)
        for tc in tool_calls:
            fn = tc['function']['name']
            raw = tc['function'].get('arguments', {})
            args = raw if isinstance(raw, dict) else json.loads(raw)
            yield ('tool_call', fn, args, gen)
            t1 = time.time()
            try:
                result = TOOLS[fn](**args)
            except Exception as ex:
                result = {'error': str(ex)}
            exec_t = time.time() - t1
            yield ('tool_result', fn, result, exec_t)
            # accumulate
            if fn == 'run_flood_detection':
                collected['detection'] = result
                collected['mask_path'] = result.get('mask_path')
                collected['prob_path'] = result.get('prob_path')
                collected['confidence'] = round((result.get('mean_confidence') or 0) * 100, 1)
                collected['flood_fraction'] = result.get('flood_fraction')
            elif fn == 'calculate_area_km2':
                collected['area_km2'] = result.get('area_km2')
            elif fn == 'get_tile_location':
                collected.update({
                    'region': result.get('region'),
                    'bbox_latlon': result.get('bbox_latlon') or result.get('bbox'),
                    'center_lat': result.get('center_lat'),
                    'center_lon': result.get('center_lon'),
                })
            elif fn == 'find_populated_places':
                collected['places'] = result.get('places', [])
                collected['place_count'] = result.get('place_count', 0)
            elif fn == 'estimate_severity':
                collected['severity_score'] = result.get('severity_score')
                collected['severity_level'] = result.get('severity_level')
            elif fn == 'get_event_context':
                collected['event_info'] = result
            messages.append({'role': 'tool', 'content': json.dumps(result)[:1500], 'tool_name': fn})
    yield ('error', 'max_turns reached')

def run_full_pipeline(tile_id):
    """Deterministic end-to-end: run every tool in order. Used when user uploads a tile or chooses 'full report'."""
    r = {'tile_id': tile_id}
    det = run_flood_detection(tile_id)
    if 'error' in det:
        return {**r, 'error': det['error']}
    r['detection'] = det
    r['mask_path'] = det['mask_path']
    r['prob_path'] = det.get('prob_path')
    r['confidence'] = round(det['mean_confidence'] * 100, 1)
    r['flood_fraction'] = det['flood_fraction']
    area = calculate_area_km2(det['mask_path']); r['area_km2'] = area['area_km2']
    loc = get_tile_location(tile_id); r.update({
        'region': loc['region'], 'bbox_latlon': loc['bbox_latlon'],
        'center_lat': loc['center_lat'], 'center_lon': loc['center_lon'],
    })
    pl = find_populated_places(loc['bbox_latlon']); r['places'] = pl.get('places', []); r['place_count'] = pl.get('place_count', 0)
    sv = estimate_severity(r['area_km2'], r['place_count'], det['mean_confidence'])
    r['severity_score'] = sv['severity_score']; r['severity_level'] = sv['severity_level']
    r['event_info'] = get_event_context(r['region'])
    r['flood_pct'] = round(r['flood_fraction'] * 100, 2) if r.get('flood_fraction') else 0
    return r

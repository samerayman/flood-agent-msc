import os, gc, json, math, time, shutil, requests
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
from rasterio.warp import transform_bounds
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import folium
from folium.plugins import MiniMap
from IPython.display import display, HTML, IFrame
from datetime import datetime

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
else:
    print('Running on CPU - UNet inference ~30 sec/tile')

# Local Windows paths
DATA_ROOT = Path(r'C:\Users\Samer\Desktop\Dataset\sen1floods11_s2')
S2_DIR   = DATA_ROOT / 'S2Hand'
S1_DIR   = DATA_ROOT / 'S1Hand'
MASK_DIR = DATA_ROOT / 'LabelHand'
CHECKPOINT_PATH = r'C:\Users\Samer\Downloads\att_fold1.pth'

OUTPUT_DIR = Path(r'C:\Users\Samer\agentic_v2_outputs')
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
(OUTPUT_DIR / 'maps').mkdir(exist_ok=True)
(OUTPUT_DIR / 'dashboards').mkdir(exist_ok=True)
(OUTPUT_DIR / 'visualizations').mkdir(exist_ok=True)

print(f'Data root: {DATA_ROOT}')
for p, name in [(S2_DIR, 'S2Hand'), (S1_DIR, 'S1Hand'), (MASK_DIR, 'LabelHand')]:
    count = len(list(p.glob('*.tif'))) if p.exists() else 0
    status = 'OK' if count > 0 else 'NOT FOUND'
    print(f'  {name}: {count} tiles [{status}]')
if os.path.exists(CHECKPOINT_PATH):
    size = os.path.getsize(CHECKPOINT_PATH) / 1e6
    print(f'  Checkpoint: OK att_fold1.pth ({size:.0f} MB)')
else:
    print(f'  Checkpoint: NOT FOUND at {CHECKPOINT_PATH}')

# SEN1Floods11 event metadata
FLOOD_EVENTS = {
    'Bolivia':   {'event': 'Bolivia Flooding',             'date': 'February-March 2018',  'description': "Severe flooding along Bolivia's Mamore and Beni rivers displaced thousands."},
    'Ghana':     {'event': 'Ghana Floods',                 'date': 'September 2017',       'description': 'Seasonal flooding in northern Ghana affected Tamale and surrounding areas.'},
    'India':     {'event': 'India Monsoon Floods',         'date': 'July-August 2018',     'description': 'Kerala experienced its worst flooding in nearly a century.'},
    'Mekong':    {'event': 'Mekong Delta Flooding',        'date': 'July-October 2018',    'description': 'Record water levels along the Mekong River affected multiple countries.'},
    'Myanmar':   {'event': 'Myanmar Floods',               'date': 'July-August 2018',     'description': 'Monsoon flooding in Myanmar displaced over 150,000 people.'},
    'Nigeria':   {'event': 'Nigeria Floods',               'date': 'September 2018',       'description': 'Niger and Benue river flooding affected 12 states across Nigeria.'},
    'Pakistan':  {'event': 'Pakistan Monsoon Floods',      'date': 'July-September 2018',  'description': 'Monsoon rains caused widespread flooding across Pakistan.'},
    'Paraguay':  {'event': 'Paraguay River Floods',        'date': 'January 2018',         'description': 'Paraguay River flooding displaced communities along the riverbank.'},
    'Somalia':   {'event': 'Somalia Floods',               'date': 'April-May 2018',       'description': 'Flash floods from heavy rains affected the Shabelle River basin.'},
    'Spain':     {'event': 'Spain Flash Floods',           'date': 'September 2019',       'description': 'Mediterranean torrential rains caused flash flooding in southeastern Spain.'},
    'Sri_Lanka': {'event': 'Sri Lanka Floods',             'date': 'May 2017',             'description': 'Southwest monsoon caused severe flooding and landslides across Sri Lanka.'},
    'USA':       {'event': 'Hurricane Florence / US Flooding', 'date': 'September 2018',  'description': 'Hurricane Florence caused catastrophic flooding across the Carolinas.'},
}
print(f'Loaded metadata for {len(FLOOD_EVENTS)} flood events')

# AttUNetGN model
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
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Linear(channels * 2, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        b, c, _, _ = x.shape
        avg = self.avg_pool(x).view(b, c)
        mx  = self.max_pool(x).view(b, c)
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
        s = self.W_skip(skip)
        g = self.W_gate(gate)
        return skip * self.psi(self.relu(s + g))

class AttUNetGN(nn.Module):
    def __init__(self, in_channels=13):
        super().__init__()
        self.spectral_att = SpectralAttention(in_channels)
        self.enc1 = DoubleConvGN(in_channels, 64)
        self.enc2 = DoubleConvGN(64, 128)
        self.enc3 = DoubleConvGN(128, 256)
        self.enc4 = DoubleConvGN(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConvGN(512, 1024, dropout=0.4)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.ag4 = SpatialAttentionGate(512, 512)
        self.ag3 = SpatialAttentionGate(256, 256)
        self.ag2 = SpatialAttentionGate(128, 128)
        self.ag1 = SpatialAttentionGate(64, 64)
        self.dec4 = DoubleConvGN(1024, 512, dropout=0.3)
        self.dec3 = DoubleConvGN(512, 256, dropout=0.2)
        self.dec2 = DoubleConvGN(256, 128)
        self.dec1 = DoubleConvGN(128, 64)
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

flood_model = AttUNetGN(in_channels=13).to(device)
flood_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
flood_model.eval()
print(f'AttUNetGN loaded ({sum(p.numel() for p in flood_model.parameters()):,} params) on {device}')

# Normalization stats for 13-band S2-only model (checkpoint att_fold1.pth is S2-only)
S2_MEAN = np.array([1023.0, 990.0, 829.0, 861.0, 1175.0, 1892.0, 2163.0, 2137.0, 2321.0, 590.0, 18.0, 1928.0, 1216.0], dtype=np.float32)
S2_STD  = np.array([ 880.0, 720.0, 690.0, 870.0,  750.0, 1050.0, 1270.0, 1260.0, 1300.0, 390.0, 32.0, 1100.0,  920.0], dtype=np.float32)
print('Normalization stats loaded (13 bands, S2-only)')

# 9 tools
def run_flood_detection(tile_id):
    try:
        s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
        gt_path = list(MASK_DIR.glob(f'{tile_id}*'))[0]
    except IndexError:
        return {'status': 'error', 'message': f'Tile {tile_id} not found'}
    with rasterio.open(s2_path) as src:
        s2 = src.read().astype(np.float32)
        profile = src.profile.copy()
    img = s2  # 13-channel S2-only (checkpoint has no SAR input)
    with rasterio.open(gt_path) as src:
        gt = src.read(1)
    img[~np.isfinite(img)] = 0.0
    img_norm = (img - S2_MEAN[:, None, None]) / (S2_STD[:, None, None] + 1e-6)
    img_norm = np.clip(img_norm, -5.0, 5.0)
    tensor = torch.from_numpy(img_norm).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = flood_model(tensor)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
    valid = (gt >= 0).astype(np.float32)
    pred_mask = ((probs > 0.5) * valid).astype(np.uint8)
    mask_path = str(OUTPUT_DIR / 'visualizations' / f'{tile_id}_PREDICTED.tif')
    profile.update(count=1, dtype='uint8')
    with rasterio.open(mask_path, 'w', **profile) as dst:
        dst.write(pred_mask[np.newaxis])
    flood_pixels = int(pred_mask.sum())
    valid_pixels = int(valid.sum())
    total_pixels = pred_mask.size
    flood_conf = float(probs[pred_mask == 1].mean()) if flood_pixels > 0 else 0.0
    return {
        'status': 'success',
        'tile_id': tile_id,
        'mask_path': mask_path,
        'flood_pixels': flood_pixels,
        'valid_pixels': valid_pixels,
        'total_pixels': total_pixels,
        'valid_fraction': round(valid_pixels / total_pixels, 4),
        'flood_fraction_of_valid': round(flood_pixels / max(valid_pixels, 1), 4),
        'mean_confidence': round(flood_conf, 4),
    }

def calculate_area_km2(mask_path):
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
    flood_px = int((mask == 1).sum())
    return {'area_km2': round(flood_px * 100 / 1_000_000, 2), 'flood_pixels': flood_px}

def get_tile_location(tile_id):
    try:
        s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
    except IndexError:
        return {'status': 'error', 'message': f'Tile {tile_id} not found'}
    with rasterio.open(s2_path) as src:
        bounds = src.bounds
        crs = src.crs
    try:
        lon_min, lat_min, lon_max, lat_max = transform_bounds(crs, 'EPSG:4326', *bounds)
    except Exception:
        lon_min, lat_min, lon_max, lat_max = bounds.left, bounds.bottom, bounds.right, bounds.top
    return {
        'region': tile_id.split('_')[0],
        'bbox_latlon': [round(lat_min, 4), round(lon_min, 4), round(lat_max, 4), round(lon_max, 4)],
        'center_lat': round((lat_min + lat_max) / 2, 4),
        'center_lon': round((lon_min + lon_max) / 2, 4),
    }

def find_populated_places(bbox):
    lat_min, lon_min, lat_max, lon_max = bbox
    query = f'[out:json][timeout:10];(node["place"~"city|town|village"]({lat_min},{lon_min},{lat_max},{lon_max}););out body 15;'
    try:
        r = requests.post('https://overpass-api.de/api/interpreter', data={'data': query}, timeout=15)
        data = r.json()
        places = []
        for el in data.get('elements', [])[:15]:
            places.append({
                'name': el.get('tags', {}).get('name', 'Unknown'),
                'type': el.get('tags', {}).get('place', ''),
                'population': el.get('tags', {}).get('population', 'N/A'),
                'lat': round(el.get('lat', 0), 4),
                'lon': round(el.get('lon', 0), 4),
            })
        return {'place_count': len(places), 'places': places}
    except Exception as e:
        return {'place_count': 0, 'places': [], 'error': str(e)}

def estimate_severity(area_km2, place_count, mean_confidence):
    if   area_km2 < 0.5: area_score = 1
    elif area_km2 < 2:   area_score = 2
    elif area_km2 < 5:   area_score = 3
    elif area_km2 < 10:  area_score = 4
    elif area_km2 < 20:  area_score = 5
    else:                area_score = 6
    if   place_count == 0: pop_score = 0
    elif place_count == 1: pop_score = 1
    elif place_count <= 3: pop_score = 2
    else:                  pop_score = 3
    conf_penalty = 0
    if   mean_confidence < 0.5: conf_penalty = 2
    elif mean_confidence < 0.7: conf_penalty = 1
    score = max(1, min(10, area_score + pop_score - conf_penalty + 1))
    if   score <= 3: level = 'LOW'
    elif score <= 6: level = 'MODERATE'
    elif score <= 8: level = 'HIGH'
    else:            level = 'CRITICAL'
    return {
        'severity_score': score,
        'severity_level': level,
        'breakdown': {'area_component': area_score, 'population_component': pop_score, 'confidence_penalty': conf_penalty},
    }

def get_event_context(region):
    info = FLOOD_EVENTS.get(region)
    if info:
        return {'status': 'found', 'region': region, **info}
    for key, val in FLOOD_EVENTS.items():
        if key.lower() in region.lower() or region.lower() in key.lower():
            return {'status': 'found', 'region': key, **val}
    return {'status': 'not_found', 'region': region, 'message': 'No metadata'}

def generate_flood_map(tile_id, mask_path, bbox, flood_fraction, severity_level):
    lat_min, lon_min, lat_max, lon_max = bbox
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    m = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles='OpenStreetMap', control_scale=True)
    folium.TileLayer(tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', attr='Esri', name='Satellite', overlay=False).add_to(m)
    severity_colors = {'LOW': '#2E8B6A', 'MODERATE': '#D4880F', 'HIGH': '#CC3333', 'CRITICAL': '#8B0000'}
    color = severity_colors.get(severity_level, '#CC3333')
    folium.Rectangle(
        bounds=[[lat_min, lon_min], [lat_max, lon_max]],
        color=color, weight=3, fill=True, fillColor=color, fillOpacity=0.15,
        popup=f'<b>{tile_id}</b><br>Flood: {flood_fraction*100:.1f}%<br>Severity: {severity_level}',
        tooltip=f'{tile_id} - {severity_level}',
    ).add_to(m)
    folium.Marker(
        [center_lat, center_lon],
        popup=f'<b>{tile_id}</b><br>Flood coverage: {flood_fraction*100:.1f}%',
        icon=folium.Icon(color='red' if severity_level in ['HIGH', 'CRITICAL'] else 'orange', icon='exclamation-triangle', prefix='fa'),
    ).add_to(m)
    folium.LayerControl().add_to(m)
    MiniMap().add_to(m)
    map_path = str(OUTPUT_DIR / 'maps' / f'{tile_id}_flood_map.html')
    m.save(map_path)
    return {'status': 'success', 'map_path': map_path, 'center': [center_lat, center_lon]}

def visualize_flood_overlay(tile_id):
    try:
        s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
        gt_path = list(MASK_DIR.glob(f'{tile_id}*'))[0]
        pred_path = OUTPUT_DIR / 'visualizations' / f'{tile_id}_PREDICTED.tif'
    except IndexError:
        return {'status': 'error', 'message': f'Tile {tile_id} not found'}
    with rasterio.open(s2_path) as src:
        s2 = src.read().astype(np.float32)
    with rasterio.open(gt_path) as src:
        gt = src.read(1)
    with rasterio.open(pred_path) as src:
        pred = src.read(1)
    rgb = np.stack([s2[3], s2[2], s2[1]], axis=0)
    rgb[~np.isfinite(rgb)] = 0
    for i in range(3):
        p2, p98 = np.percentile(rgb[i][rgb[i] > 0], [2, 98]) if (rgb[i] > 0).any() else (0, 1)
        rgb[i] = np.clip((rgb[i] - p2) / (p98 - p2 + 1e-6), 0, 1)
    rgb = np.transpose(rgb, (1, 2, 0))
    valid = (gt >= 0)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(rgb)
    flood_overlay = np.zeros((*pred.shape, 4))
    flood_overlay[pred == 1] = [0, 0.4, 1.0, 0.45]
    axes[0].imshow(flood_overlay)
    axes[0].set_title('RGB + Flood Overlay', fontsize=14, fontweight='bold'); axes[0].axis('off')
    gt_display = np.ones((*gt.shape, 3)) * 0.85
    gt_display[gt == 1] = [0.1, 0.4, 0.9]
    gt_display[gt == 0] = [0.85, 0.85, 0.85]
    gt_display[~valid] = [0.3, 0.3, 0.3]
    axes[1].imshow(gt_display); axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold'); axes[1].axis('off')
    pred_display = np.ones((*pred.shape, 3)) * 0.85
    pred_display[pred == 1] = [0.1, 0.4, 0.9]
    pred_display[(pred == 0) & valid] = [0.85, 0.85, 0.85]
    pred_display[~valid] = [0.3, 0.3, 0.3]
    axes[2].imshow(pred_display); axes[2].set_title('Model Prediction', fontsize=14, fontweight='bold'); axes[2].axis('off')
    from matplotlib.patches import Patch
    legend = [Patch(color=[0.1, 0.4, 0.9], label='Flood'), Patch(color=[0.85, 0.85, 0.85], label='Land'), Patch(color=[0.3, 0.3, 0.3], label='No-data/Cloud')]
    fig.legend(handles=legend, loc='lower center', ncol=3, fontsize=11, frameon=True)
    fig.suptitle(f'Flood Detection - {tile_id}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    viz_path = str(OUTPUT_DIR / 'visualizations' / f'{tile_id}_overlay.png')
    plt.savefig(viz_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()
    flood_pct = float(pred[valid].sum() / max(valid.sum(), 1) * 100)
    return {'status': 'success', 'visualization_path': viz_path, 'flood_pct': round(flood_pct, 2)}

def generate_dashboard(tile_id, results):
    r = results
    severity_colors = {'LOW': '#2E8B6A', 'MODERATE': '#D4880F', 'HIGH': '#CC3333', 'CRITICAL': '#8B0000'}
    sev_color = severity_colors.get(r.get('severity_level', ''), '#888')
    gauge_pct = r.get('severity_score', 1) / 10 * 100
    places_html = ''
    if r.get('places'):
        for p in r['places']:
            places_html += f"<li>{p['name']} ({p['type']}, pop: {p.get('population', 'N/A')})</li>"
    else:
        places_html = '<li>No registered settlements within tile bounds</li>'
    event_html = ''
    if r.get('event_info') and r['event_info'].get('status') == 'found':
        ei = r['event_info']
        event_html = f"<div style='background:#f0f4ff;padding:12px;border-radius:8px;margin:10px 0;border-left:4px solid #2B579A;'><b>{ei.get('event', 'Unknown Event')}</b> - {ei.get('date', '')}<br><span style='color:#555'>{ei.get('description', '')}</span></div>"
    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:800px;margin:0 auto;background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 2px 20px rgba(0,0,0,0.1);">
      <div style="background:linear-gradient(135deg,#1A3A5C,#2B579A);color:white;padding:20px 24px;">
        <h2 style="margin:0;font-size:20px;">Flood Assessment Briefing</h2>
        <p style="margin:4px 0 0;opacity:0.8;font-size:13px;">{tile_id} | Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
      </div>
      <div style="display:flex;gap:12px;padding:16px 24px;background:#f8f9fa;">
        <div style="flex:1;text-align:center;background:white;padding:14px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.08);">
          <div style="font-size:28px;font-weight:bold;color:{sev_color};">{r.get('area_km2', '?')} km2</div>
          <div style="font-size:12px;color:#666;">Flooded area</div>
        </div>
        <div style="flex:1;text-align:center;background:white;padding:14px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.08);">
          <div style="font-size:28px;font-weight:bold;color:{sev_color};">{r.get('severity_score', '?')}/10</div>
          <div style="font-size:12px;color:#666;">{r.get('severity_level', '')}</div>
        </div>
        <div style="flex:1;text-align:center;background:white;padding:14px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.08);">
          <div style="font-size:28px;font-weight:bold;color:#2B579A;">{r.get('confidence', '?')}%</div>
          <div style="font-size:12px;color:#666;">Model confidence</div>
        </div>
        <div style="flex:1;text-align:center;background:white;padding:14px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.08);">
          <div style="font-size:28px;font-weight:bold;color:#555;">{r.get('flood_pct', '?')}%</div>
          <div style="font-size:12px;color:#666;">Tile flooded</div>
        </div>
      </div>
      <div style="padding:0 24px 16px;">
        <div style="background:#e9ecef;border-radius:10px;height:20px;overflow:hidden;">
          <div style="width:{gauge_pct}%;height:100%;background:{sev_color};border-radius:10px;transition:width 0.5s;"></div>
        </div>
      </div>
      {event_html}
      <div style="padding:8px 24px;">
        <h3 style="color:#1A3A5C;margin:8px 0;">Location</h3>
        <p style="margin:4px 0;color:#555;">Region: <b>{r.get('region', '')}</b> | Center: {r.get('center_lat', '')}, {r.get('center_lon', '')}</p>
      </div>
      <div style="padding:8px 24px;">
        <h3 style="color:#1A3A5C;margin:8px 0;">Exposure Assessment</h3>
        <ul style="color:#555;margin:4px 0;">{places_html}</ul>
      </div>
      <div style="padding:8px 24px 20px;">
        <h3 style="color:#1A3A5C;margin:8px 0;">Recommended Actions</h3>
        <div style="background:#fff3cd;padding:12px;border-radius:8px;border-left:4px solid {sev_color};">
          {r.get('actions_html', '<p>Awaiting agent assessment.</p>')}
        </div>
      </div>
    </div>
    """
    dash_path = str(OUTPUT_DIR / 'dashboards' / f'{tile_id}_dashboard.html')
    with open(dash_path, 'w', encoding='utf-8') as f:
        f.write(html)
    return {'status': 'success', 'dashboard_path': dash_path}

TOOLS = {
    'run_flood_detection': run_flood_detection,
    'calculate_area_km2': calculate_area_km2,
    'get_tile_location': get_tile_location,
    'find_populated_places': find_populated_places,
    'estimate_severity': estimate_severity,
    'get_event_context': get_event_context,
    'generate_flood_map': generate_flood_map,
    'visualize_flood_overlay': visualize_flood_overlay,
    'generate_dashboard': generate_dashboard,
}
print(f'{len(TOOLS)} tools registered')

# LLM: local Ollama server (Qwen 2.5 7B)
import ollama
OLLAMA_MODEL = 'qwen2.5:7b'
try:
    models = ollama.list()
    names = [m.get('model', m.get('name', '')) for m in models.get('models', [])]
    print('Ollama models available:', names)
    if not any(OLLAMA_MODEL in n for n in names):
        print(f'  {OLLAMA_MODEL} not pulled yet. Run in a terminal:  ollama pull {OLLAMA_MODEL}')
    else:
        print(f'Ready to use {OLLAMA_MODEL}')
except Exception as e:
    print(f'Could not reach Ollama server: {e}')
    print('Install Ollama from https://ollama.com/download and run:  ollama pull qwen2.5:7b')

SYSTEM_PROMPT = """You are a flood disaster assessment agent. You analyze satellite imagery to produce structured flood briefings.

You have these tools:

1. run_flood_detection(tile_id)
2. calculate_area_km2(mask_path)
3. get_tile_location(tile_id)
4. find_populated_places(bbox)
5. estimate_severity(area_km2, place_count, mean_confidence)
6. get_event_context(region)
7. generate_flood_map(tile_id, mask_path, bbox, flood_fraction, severity_level)
8. visualize_flood_overlay(tile_id)
9. generate_dashboard(tile_id, results)

WORKFLOW:
1. Run flood detection on the tile
2. Calculate area in km2
3. Get tile location
4. Find populated places
5. Estimate severity
6. Get event context
7. Generate flood map
8. Generate visualization
9. Generate dashboard with all collected data
10. Write FINAL_ANSWER with structured briefing

Call tools by responding with ONLY a JSON object:
{"tool": "tool_name", "args": {"param": "value"}}

When done, respond with:
{"tool": "FINAL_ANSWER", "args": {"answer": "Your structured briefing here"}}

IMPORTANT: Only output JSON. No other text. One tool call per response.
"""

def run_agent(user_query, max_turns=15):
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': user_query},
    ]
    collected_results = {}
    turn = 0
    print('='*70); print('FLOOD ASSESSMENT AGENT'); print('='*70)
    print(f'Query: {user_query}'); print('='*70)
    while turn < max_turns:
        turn += 1
        resp = ollama.chat(model=OLLAMA_MODEL, messages=messages, options={'temperature': 0.1, 'num_predict': 1024})
        response = resp['message']['content'].strip()
        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                action = json.loads(response[start:end])
            else:
                print(f'  Turn {turn}: no JSON, retrying')
                messages.append({'role': 'assistant', 'content': response})
                messages.append({'role': 'user', 'content': 'Please respond with a JSON tool call.'})
                continue
        except json.JSONDecodeError:
            print(f'  Turn {turn}: invalid JSON, retrying')
            messages.append({'role': 'assistant', 'content': response})
            messages.append({'role': 'user', 'content': 'Respond with: {"tool":"tool_name","args":{...}}'})
            continue
        tool_name = action.get('tool', '')
        args = action.get('args', {})
        if tool_name == 'FINAL_ANSWER':
            print('='*70); print(f'FINAL BRIEFING (Turn {turn})'); print('='*70)
            print(args.get('answer', 'No answer'))
            return {'answer': args.get('answer', ''), 'results': collected_results, 'turns': turn}
        if tool_name in TOOLS:
            print(f'  Turn {turn}: {tool_name}({json.dumps(args)[:80]}...)')
            t0 = time.time()
            try:
                result = TOOLS[tool_name](**args)
                print(f'     done in {time.time()-t0:.1f}s')
                if   tool_name == 'run_flood_detection':
                    collected_results['detection'] = result
                    collected_results['confidence'] = round(result.get('mean_confidence', 0) * 100, 1)
                elif tool_name == 'calculate_area_km2':
                    collected_results['area_km2'] = result.get('area_km2')
                elif tool_name == 'get_tile_location':
                    collected_results['location'] = result
                    collected_results['region'] = result.get('region')
                    collected_results['center_lat'] = result.get('center_lat')
                    collected_results['center_lon'] = result.get('center_lon')
                elif tool_name == 'find_populated_places':
                    collected_results['places'] = result.get('places', [])
                elif tool_name == 'estimate_severity':
                    collected_results['severity_score'] = result.get('severity_score')
                    collected_results['severity_level'] = result.get('severity_level')
                elif tool_name == 'get_event_context':
                    collected_results['event_info'] = result
                elif tool_name == 'generate_flood_map':
                    collected_results['map_path'] = result.get('map_path')
                elif tool_name == 'visualize_flood_overlay':
                    collected_results['viz_path'] = result.get('visualization_path')
                    collected_results['flood_pct'] = result.get('flood_pct')
                elif tool_name == 'generate_dashboard':
                    collected_results['dashboard_path'] = result.get('dashboard_path')
            except Exception as e:
                result = {'error': str(e)}
                print(f'     ERROR: {e}')
            messages.append({'role': 'assistant', 'content': response})
            messages.append({'role': 'user', 'content': f'Tool result: {json.dumps(result)}'})
        else:
            print(f'  Turn {turn}: unknown tool {tool_name!r}')
            messages.append({'role': 'assistant', 'content': response})
            messages.append({'role': 'user', 'content': f'Unknown tool {tool_name!r}. Available: {list(TOOLS.keys())}'})
    return {'answer': 'Max turns reached', 'results': collected_results, 'turns': turn}

print('Agent loop ready')

# Rank tiles by GROUND TRUTH flood coverage (fast - just reads label masks)
print('Ranking tiles by ground truth flood coverage (label-based, no inference)...')
gt_rankings = []
for gt_path in sorted(MASK_DIR.glob('*_LabelHand.tif')):
    tid = gt_path.stem.replace('_LabelHand', '')
    with rasterio.open(gt_path) as src:
        gt = src.read(1)
    valid = (gt >= 0)
    if valid.sum() < 0.5 * gt.size:
        continue
    flood_frac = (gt == 1).sum() / max(valid.sum(), 1)
    gt_rankings.append({
        'tile_id': tid,
        'gt_flood_frac': float(flood_frac),
        'gt_flood_km2': float((gt == 1).sum()) * 100 / 1e6,
    })
gt_rankings.sort(key=lambda x: x['gt_flood_km2'], reverse=True)
print(f'Ranked {len(gt_rankings)} valid tiles\n')

severe = gt_rankings[0]
medium = gt_rankings[len(gt_rankings) // 2]
low_cands = [r for r in gt_rankings if r['gt_flood_km2'] > 0.1]
low = low_cands[-1] if low_cands else gt_rankings[-1]

print(f"SEVERE: {severe['tile_id']} - {severe['gt_flood_km2']:.2f} km2 flood (GT)")
print(f"MEDIUM: {medium['tile_id']} - {medium['gt_flood_km2']:.2f} km2 flood (GT)")
print(f"LOW:    {low['tile_id']} - {low['gt_flood_km2']:.2f} km2 flood (GT)")

# Run agent on the SEVERE tile (change to medium/low for other demos)
tile_to_analyze = severe['tile_id']
demo_result = run_agent(f'Analyze the flood situation in tile {tile_to_analyze}. Run all tools including map, visualization, and dashboard.')

# Display results
r = demo_result['results']
if r.get('viz_path') and os.path.exists(r['viz_path']):
    from IPython.display import Image as IPImage
    print('Flood Visualization:')
    display(IPImage(filename=r['viz_path'], width=800))
if r.get('map_path') and os.path.exists(r['map_path']):
    print('\nInteractive Flood Map:')
    display(IFrame(r['map_path'], width=800, height=500))
if r.get('dashboard_path') and os.path.exists(r['dashboard_path']):
    print('\nAssessment Dashboard:')
    with open(r['dashboard_path'], encoding='utf-8') as f:
        display(HTML(f.read()))
print(f"\nDemo complete in {demo_result['turns']} agent turns")

# Save rankings to disk
with open(OUTPUT_DIR / 'scan_results.json', 'w') as f:
    json.dump(gt_rankings, f, indent=2)
print(f'Saved outputs to {OUTPUT_DIR}')
for sub in ['maps', 'dashboards', 'visualizations']:
    files = list((OUTPUT_DIR / sub).glob('*'))
    print(f'  {sub}: {len(files)} files')

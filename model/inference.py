"""Flood Assessment Pipeline v3 - Local edition with fixes.

Changes vs. v2:
- Agent falls back to synthesized briefing after 2 invalid JSON turns.
- collected_results auto-merged into generate_dashboard (no blank fields).
- New tool generate_report_page: single HTML with map + dashboard + full report.
- Loops over severe / medium / low tiles (all 3 scenarios).
"""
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
import folium
from folium.plugins import MiniMap
from datetime import datetime
import ollama

# ---------- Paths ----------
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
(OUTPUT_DIR / 'reports').mkdir(exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
for p, name in [(S2_DIR, 'S2Hand'), (S1_DIR, 'S1Hand'), (MASK_DIR, 'LabelHand')]:
    print(f'  {name}: {len(list(p.glob("*.tif")))} tiles')

OLLAMA_MODEL = 'qwen2.5:7b'
print(f'LLM: {OLLAMA_MODEL}')

# ---------- Metadata ----------
FLOOD_EVENTS = {
    'Bolivia':   {'event': 'Bolivia Flooding',             'date': 'February-March 2018',  'description': "Severe flooding along Bolivia's Mamore and Beni rivers displaced thousands."},
    'Ghana':     {'event': 'Ghana Floods',                 'date': 'September 2017',       'description': 'Seasonal flooding in northern Ghana affected Tamale and surrounding areas.'},
    'India':     {'event': 'India Monsoon Floods',         'date': 'July-August 2018',     'description': 'Kerala experienced its worst flooding in nearly a century.'},
    'Mekong':    {'event': 'Mekong Delta Flooding',        'date': 'July-October 2018',    'description': 'Record water levels along the Mekong River affected multiple countries.'},
    'Myanmar':   {'event': 'Myanmar Floods',               'date': 'July-August 2018',     'description': 'Monsoon flooding in Myanmar displaced over 150,000 people.'},
    'Nigeria':   {'event': 'Nigeria Floods',               'date': 'September 2018',       'description': 'Niger and Benue river flooding affected 12 states across Nigeria.'},
    'Pakistan':  {'event': 'Pakistan Monsoon Floods',      'date': 'July-September 2018', 'description': 'Monsoon rains caused widespread flooding across Pakistan.'},
    'Paraguay':  {'event': 'Paraguay River Floods',        'date': 'January 2018',        'description': 'Paraguay River flooding displaced communities along the riverbank.'},
    'Somalia':   {'event': 'Somalia Floods',               'date': 'April-May 2018',      'description': 'Flash floods from heavy rains affected the Shabelle River basin.'},
    'Spain':     {'event': 'Spain Flash Floods',           'date': 'September 2019',      'description': 'Mediterranean torrential rains caused flash flooding in southeastern Spain.'},
    'Sri_Lanka': {'event': 'Sri Lanka Floods',             'date': 'May 2017',            'description': 'Southwest monsoon caused severe flooding and landslides across Sri Lanka.'},
    'USA':       {'event': 'Hurricane Florence / US Flooding', 'date': 'September 2018',  'description': 'Hurricane Florence caused catastrophic flooding across the Carolinas.'},
}

# ---------- Model ----------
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
    def __init__(self, in_channels=13):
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

flood_model = AttUNetGN(in_channels=13).to(device)
flood_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
flood_model.eval()
print(f'Model: {sum(p.numel() for p in flood_model.parameters()):,} params\n')

S2_MEAN = np.array([1023.0, 990.0, 829.0, 861.0, 1175.0, 1892.0, 2163.0, 2137.0, 2321.0, 590.0, 18.0, 1928.0, 1216.0], dtype=np.float32)
S2_STD  = np.array([ 880.0, 720.0, 690.0, 870.0,  750.0, 1050.0, 1270.0, 1260.0, 1300.0, 390.0, 32.0, 1100.0,  920.0], dtype=np.float32)

# ---------- Tools ----------
def run_flood_detection(tile_id):
    try:
        s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
        gt_path = list(MASK_DIR.glob(f'{tile_id}*'))[0]
    except IndexError:
        return {'status': 'error', 'message': f'Tile {tile_id} not found'}
    with rasterio.open(s2_path) as src:
        s2 = src.read().astype(np.float32); profile = src.profile.copy()
    with rasterio.open(gt_path) as src:
        gt = src.read(1)
    img = s2
    img[~np.isfinite(img)] = 0.0
    img_norm = np.clip((img - S2_MEAN[:, None, None]) / (S2_STD[:, None, None] + 1e-6), -5.0, 5.0)
    tensor = torch.from_numpy(img_norm).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(flood_model(tensor)).squeeze().cpu().numpy()
    valid = (gt >= 0).astype(np.float32)
    pred_mask = ((probs > 0.5) * valid).astype(np.uint8)
    mask_path = str(OUTPUT_DIR / 'visualizations' / f'{tile_id}_PREDICTED.tif')
    profile.update(count=1, dtype='uint8')
    with rasterio.open(mask_path, 'w', **profile) as dst:
        dst.write(pred_mask[np.newaxis])
    flood_pixels = int(pred_mask.sum()); valid_pixels = int(valid.sum())
    return {
        'status': 'success', 'tile_id': tile_id, 'mask_path': mask_path,
        'flood_pixels': flood_pixels, 'valid_pixels': valid_pixels,
        'total_pixels': int(pred_mask.size),
        'valid_fraction': round(valid_pixels / pred_mask.size, 4),
        'flood_fraction_of_valid': round(flood_pixels / max(valid_pixels, 1), 4),
        'mean_confidence': round(float(probs[pred_mask == 1].mean()) if flood_pixels > 0 else 0.0, 4),
    }

def calculate_area_km2(mask_path):
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
    flood_px = int((mask == 1).sum())
    return {'area_km2': round(flood_px * 100 / 1_000_000, 2), 'flood_pixels': flood_px}

def get_tile_location(tile_id):
    s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
    with rasterio.open(s2_path) as src:
        bounds = src.bounds; crs = src.crs
    lon_min, lat_min, lon_max, lat_max = transform_bounds(crs, 'EPSG:4326', *bounds)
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
        places = [{
            'name': el.get('tags', {}).get('name', 'Unknown'),
            'type': el.get('tags', {}).get('place', ''),
            'population': el.get('tags', {}).get('population', 'N/A'),
            'lat': round(el.get('lat', 0), 4), 'lon': round(el.get('lon', 0), 4),
        } for el in data.get('elements', [])[:15]]
        return {'place_count': len(places), 'places': places}
    except Exception as e:
        return {'place_count': 0, 'places': [], 'error': str(e)}

def estimate_severity(area_km2, place_count, mean_confidence):
    # Granular area score 0-7
    if   area_km2 < 0.1:  a = 0
    elif area_km2 < 0.5:  a = 1
    elif area_km2 < 1.0:  a = 2
    elif area_km2 < 2.5:  a = 3
    elif area_km2 < 5.0:  a = 4
    elif area_km2 < 10.0: a = 5
    elif area_km2 < 20.0: a = 6
    else:                 a = 7
    # Population exposure 0-4
    if   place_count == 0: p = 0
    elif place_count == 1: p = 1
    elif place_count <= 3: p = 2
    elif place_count <= 7: p = 3
    else:                  p = 4
    c = 2 if mean_confidence < 0.5 else 1 if mean_confidence < 0.7 else 0
    s = max(1, min(10, a + p - c))
    level = 'LOW' if s <= 2 else 'MODERATE' if s <= 5 else 'HIGH' if s <= 8 else 'CRITICAL'
    return {'severity_score': s, 'severity_level': level,
            'breakdown': {'area_component': a, 'population_component': p, 'confidence_penalty': c}}

def get_event_context(region):
    info = FLOOD_EVENTS.get(region)
    if info:
        return {'status': 'found', 'region': region, **info}
    for key, val in FLOOD_EVENTS.items():
        if key.lower().replace('_', '').replace('-', '') in region.lower().replace('_', '').replace('-', ''):
            return {'status': 'found', 'region': key, **val}
        if region.lower().replace('_', '').replace('-', '') in key.lower().replace('_', '').replace('-', ''):
            return {'status': 'found', 'region': key, **val}
    return {'status': 'not_found', 'region': region, 'message': 'No metadata'}

def generate_flood_map(tile_id, bbox, flood_fraction, severity_level, **_):
    lat_min, lon_min, lat_max, lon_max = bbox
    cx, cy = (lon_min + lon_max) / 2, (lat_min + lat_max) / 2
    m = folium.Map(location=[cy, cx], zoom_start=12, tiles='OpenStreetMap', control_scale=True)
    folium.TileLayer(tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                     attr='Esri', name='Satellite', overlay=False).add_to(m)
    colors = {'LOW': '#2E8B6A', 'MODERATE': '#D4880F', 'HIGH': '#CC3333', 'CRITICAL': '#8B0000'}
    color = colors.get(severity_level, '#CC3333')
    folium.Rectangle(bounds=[[lat_min, lon_min], [lat_max, lon_max]], color=color, weight=3,
                     fill=True, fillColor=color, fillOpacity=0.15,
                     popup=f'<b>{tile_id}</b><br>Flood: {flood_fraction*100:.1f}%<br>Severity: {severity_level}',
                     tooltip=f'{tile_id} - {severity_level}').add_to(m)
    folium.Marker([cy, cx], popup=f'<b>{tile_id}</b><br>Flood: {flood_fraction*100:.1f}%',
                  icon=folium.Icon(color='red' if severity_level in ['HIGH', 'CRITICAL'] else 'orange',
                                   icon='exclamation-triangle', prefix='fa')).add_to(m)
    folium.LayerControl().add_to(m)
    MiniMap().add_to(m)
    map_path = str(OUTPUT_DIR / 'maps' / f'{tile_id}_flood_map.html')
    m.save(map_path)
    return {'status': 'success', 'map_path': map_path, 'center': [cy, cx]}

def visualize_flood_overlay(tile_id):
    s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
    gt_path = list(MASK_DIR.glob(f'{tile_id}*'))[0]
    pred_path = OUTPUT_DIR / 'visualizations' / f'{tile_id}_PREDICTED.tif'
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
    overlay = np.zeros((*pred.shape, 4)); overlay[pred == 1] = [0, 0.4, 1.0, 0.45]
    axes[0].imshow(overlay); axes[0].set_title('RGB + Flood Overlay', fontsize=14, fontweight='bold'); axes[0].axis('off')
    gt_disp = np.ones((*gt.shape, 3)) * 0.85
    gt_disp[gt == 1] = [0.1, 0.4, 0.9]; gt_disp[gt == 0] = [0.85, 0.85, 0.85]; gt_disp[~valid] = [0.3, 0.3, 0.3]
    axes[1].imshow(gt_disp); axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold'); axes[1].axis('off')
    pd_disp = np.ones((*pred.shape, 3)) * 0.85
    pd_disp[pred == 1] = [0.1, 0.4, 0.9]; pd_disp[(pred == 0) & valid] = [0.85, 0.85, 0.85]; pd_disp[~valid] = [0.3, 0.3, 0.3]
    axes[2].imshow(pd_disp); axes[2].set_title('Model Prediction', fontsize=14, fontweight='bold'); axes[2].axis('off')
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
    colors = {'LOW': '#2E8B6A', 'MODERATE': '#D4880F', 'HIGH': '#CC3333', 'CRITICAL': '#8B0000'}
    sev_color = colors.get(r.get('severity_level', ''), '#888')
    gauge = r.get('severity_score', 1) / 10 * 100
    places = r.get('places', [])
    places_html = ''.join(f"<li>{p['name']} ({p['type']}, pop: {p.get('population', 'N/A')})</li>" for p in places) or '<li>No registered settlements within tile bounds</li>'
    ei = r.get('event_info') or {}
    event_html = ''
    if ei.get('status') == 'found':
        event_html = f"<div style='background:#f0f4ff;padding:12px;border-radius:8px;margin:10px 24px;border-left:4px solid #2B579A;'><b>{ei.get('event')}</b> - {ei.get('date')}<br><span style='color:#555'>{ei.get('description')}</span></div>"
    html = f"""<div style="font-family:Arial,sans-serif;max-width:900px;margin:0 auto;background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 2px 20px rgba(0,0,0,0.1);">
  <div style="background:linear-gradient(135deg,#1A3A5C,#2B579A);color:white;padding:20px 24px;">
    <h2 style="margin:0;font-size:20px;">Flood Assessment Briefing</h2>
    <p style="margin:4px 0 0;opacity:0.85;font-size:13px;">{tile_id} | Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
  </div>
  <div style="display:flex;gap:12px;padding:16px 24px;background:#f8f9fa;">
    <div style="flex:1;text-align:center;background:white;padding:14px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.08);">
      <div style="font-size:28px;font-weight:bold;color:{sev_color};">{r.get('area_km2', '?')} km&sup2;</div>
      <div style="font-size:12px;color:#666;">Flooded area</div></div>
    <div style="flex:1;text-align:center;background:white;padding:14px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.08);">
      <div style="font-size:28px;font-weight:bold;color:{sev_color};">{r.get('severity_score', '?')}/10</div>
      <div style="font-size:12px;color:#666;">{r.get('severity_level', '')}</div></div>
    <div style="flex:1;text-align:center;background:white;padding:14px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.08);">
      <div style="font-size:28px;font-weight:bold;color:#2B579A;">{r.get('confidence', '?')}%</div>
      <div style="font-size:12px;color:#666;">Model confidence</div></div>
    <div style="flex:1;text-align:center;background:white;padding:14px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.08);">
      <div style="font-size:28px;font-weight:bold;color:#555;">{r.get('flood_pct', '?')}%</div>
      <div style="font-size:12px;color:#666;">Tile flooded</div></div>
  </div>
  <div style="padding:0 24px 16px;">
    <div style="background:#e9ecef;border-radius:10px;height:20px;overflow:hidden;">
      <div style="width:{gauge}%;height:100%;background:{sev_color};border-radius:10px;transition:width 0.5s;"></div></div>
  </div>
  {event_html}
  <div style="padding:8px 24px;">
    <h3 style="color:#1A3A5C;margin:8px 0;">Location</h3>
    <p style="margin:4px 0;color:#555;">Region: <b>{r.get('region', '')}</b> | Center: {r.get('center_lat', '')}, {r.get('center_lon', '')}</p>
  </div>
  <div style="padding:8px 24px;">
    <h3 style="color:#1A3A5C;margin:8px 0;">Exposure Assessment</h3>
    <ul style="color:#555;margin:4px 0;">{places_html}</ul></div>
</div>"""
    dash_path = str(OUTPUT_DIR / 'dashboards' / f'{tile_id}_dashboard.html')
    with open(dash_path, 'w', encoding='utf-8') as f:
        f.write(html)
    return {'status': 'success', 'dashboard_path': dash_path, 'dashboard_html': html}

def synthesize_briefing(tile_id, r):
    ei = r.get('event_info') or {}
    places = r.get('places', [])
    place_str = ', '.join(p['name'] for p in places[:5]) if places else 'No registered settlements within tile bounds'
    sev = r.get('severity_level', '?')
    urgency = {'LOW': 'routine monitoring', 'MODERATE': 'prompt situational awareness', 'HIGH': 'active coordination with local authorities', 'CRITICAL': 'immediate disaster response'}.get(sev, 'assessment')
    return f"""FLOOD ASSESSMENT - {tile_id}

OVERVIEW
Severity: {sev} ({r.get('severity_score', '?')}/10) -- {urgency} warranted.
Detected flooded area: {r.get('area_km2', '?')} km2 ({r.get('flood_pct', '?')}% of tile).
Model confidence on flooded pixels: {r.get('confidence', '?')}%.

LOCATION
Region: {r.get('region', 'Unknown')}
Center coordinates: ({r.get('center_lat', '?')}, {r.get('center_lon', '?')})
Bounding box: {r.get('location', {}).get('bbox_latlon', '?')}

EXPOSURE
{place_str}

HISTORICAL CONTEXT
{('- ' + ei.get('event', 'N/A') + ' (' + ei.get('date', '') + ')') if ei.get('status') == 'found' else 'No historical flood event metadata available for this region.'}
{ei.get('description', '')}

RECOMMENDED ACTIONS
- Coordinate with local disaster management authorities for ground verification of the flood extent.
- Prioritize reconnaissance along the boundary of the detected flood polygon.
- Assess downstream impact on populated areas outside the tile footprint.
- Monitor continuing precipitation and hydrological data for secondary flooding risk.
- Review assumptions: model is Sentinel-2 optical only; clouds may mask some flood extent.
"""

def generate_report_page(tile_id, results):
    """Combine map + dashboard + briefing into one HTML page."""
    r = results
    dash_path = OUTPUT_DIR / 'dashboards' / f'{tile_id}_dashboard.html'
    map_rel = f'../maps/{tile_id}_flood_map.html'
    viz_rel = f'../visualizations/{tile_id}_overlay.png'
    dash_html = dash_path.read_text(encoding='utf-8') if dash_path.exists() else '<p>Dashboard unavailable.</p>'
    briefing = synthesize_briefing(tile_id, r)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Flood Report - {tile_id}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 0; background: #f0f2f5; color: #222; }}
  header {{ background: linear-gradient(135deg, #0b2747, #1A3A5C); color: white; padding: 24px 32px; }}
  header h1 {{ margin: 0; font-size: 26px; }}
  header p {{ margin: 6px 0 0; opacity: 0.85; }}
  nav {{ background: #1A3A5C; padding: 0 32px; }}
  nav a {{ color: white; text-decoration: none; padding: 12px 18px; display: inline-block; font-weight: 600; opacity: 0.8; }}
  nav a:hover {{ opacity: 1; background: rgba(255,255,255,0.1); }}
  section {{ padding: 32px; max-width: 1000px; margin: 0 auto; }}
  section h2 {{ color: #1A3A5C; border-bottom: 3px solid #2B579A; padding-bottom: 6px; }}
  iframe {{ width: 100%; height: 560px; border: 1px solid #ccc; border-radius: 8px; }}
  img.overlay {{ max-width: 100%; border-radius: 8px; border: 1px solid #ccc; }}
  pre.report {{ background: #fff; padding: 20px; border-radius: 8px; border-left: 4px solid #2B579A; white-space: pre-wrap; font-family: Consolas, Monaco, monospace; font-size: 13px; line-height: 1.5; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  footer {{ text-align: center; color: #888; font-size: 12px; padding: 20px; }}
</style>
</head>
<body>

<header>
  <h1>Flood Assessment Report</h1>
  <p>Tile: <b>{tile_id}</b> &middot; Region: <b>{r.get('region', 'Unknown')}</b> &middot; Severity: <b>{r.get('severity_level', '?')} ({r.get('severity_score', '?')}/10)</b> &middot; Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
</header>

<nav>
  <a href="#map">Interactive Map</a>
  <a href="#dashboard">Dashboard</a>
  <a href="#report">Full Report</a>
  <a href="#overlay">Satellite Overlay</a>
</nav>

<section id="map">
  <h2>1. Interactive Flood Map</h2>
  <iframe src="{map_rel}"></iframe>
</section>

<section id="dashboard">
  <h2>2. Dashboard</h2>
  {dash_html}
</section>

<section id="report">
  <h2>3. Full Report</h2>
  <pre class="report">{briefing}</pre>
</section>

<section id="overlay">
  <h2>4. Satellite Overlay (bonus)</h2>
  <img class="overlay" src="{viz_rel}" alt="RGB + Flood overlay"/>
</section>

<footer>SEN1Floods11 &middot; AttUNetGN (S2-only, Dice {r.get('dice', '?')}) &middot; {OLLAMA_MODEL} via Ollama</footer>

</body>
</html>"""
    report_path = OUTPUT_DIR / 'reports' / f'{tile_id}_report.html'
    report_path.write_text(html, encoding='utf-8')
    return {'status': 'success', 'report_path': str(report_path)}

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

# ---------- Agent (robust version) ----------
SYSTEM_PROMPT = """You are a flood disaster assessment agent. You respond ONLY with a JSON object of the form:
{"tool": "<tool_name>", "args": {<params>}}

Tools available:
- run_flood_detection(tile_id)
- calculate_area_km2(mask_path)
- get_tile_location(tile_id)
- find_populated_places(bbox)
- estimate_severity(area_km2, place_count, mean_confidence)
- get_event_context(region)
- generate_flood_map(tile_id, bbox, flood_fraction, severity_level)
- visualize_flood_overlay(tile_id)
- generate_dashboard(tile_id, results)

Call tools in this order: detection, area, location, places, severity, event_context, map, overlay, dashboard.
After generate_dashboard, respond with:
{"tool": "FINAL_ANSWER", "args": {"answer": "<short 1-2 sentence summary>"}}

RULES:
- One tool per response.
- No prose, no markdown, ONLY the JSON object.
"""

def run_agent(tile_id, max_turns=14, max_invalid=2):
    user_query = f'Analyze the flood situation in tile {tile_id}. Call each tool once in order, then FINAL_ANSWER.'
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': user_query}]
    collected = {'tile_id': tile_id}
    invalid_streak = 0
    print('='*70); print(f'AGENT RUN: {tile_id}'); print('='*70)
    for turn in range(1, max_turns + 1):
        t0 = time.time()
        try:
            resp = ollama.chat(model=OLLAMA_MODEL, messages=messages,
                               options={'temperature': 0.1, 'num_predict': 512})
            text = resp['message']['content'].strip()
        except Exception as e:
            print(f'  Turn {turn}: Ollama error {e}'); break
        gen_time = time.time() - t0
        # parse JSON
        action = None
        try:
            s = text.find('{'); e = text.rfind('}') + 1
            if s >= 0 and e > s:
                action = json.loads(text[s:e])
        except Exception:
            pass
        if not action:
            invalid_streak += 1
            print(f'  Turn {turn}: invalid JSON ({gen_time:.1f}s) streak={invalid_streak}')
            if invalid_streak >= max_invalid:
                print(f'  -> falling back to synthesized briefing after {invalid_streak} bad turns')
                break
            messages.append({'role': 'assistant', 'content': text})
            messages.append({'role': 'user', 'content': 'Your last reply was not valid JSON. Reply with ONLY {"tool":"...","args":{...}}'})
            continue
        invalid_streak = 0
        tool = action.get('tool', ''); args = action.get('args', {})
        if tool == 'FINAL_ANSWER':
            ans = args.get('answer', '')
            print(f'  Turn {turn}: FINAL_ANSWER ({gen_time:.1f}s): {ans[:150]}')
            collected['llm_final_answer'] = ans
            break
        if tool not in TOOLS:
            print(f'  Turn {turn}: unknown tool {tool!r} ({gen_time:.1f}s)')
            messages.append({'role': 'assistant', 'content': text})
            messages.append({'role': 'user', 'content': f'Unknown tool {tool!r}. Valid: {list(TOOLS.keys())}'})
            continue
        # Merge collected_results into generate_dashboard args
        if tool == 'generate_dashboard':
            args['results'] = {**collected, **(args.get('results') or {})}
        t1 = time.time()
        try:
            result = TOOLS[tool](**args)
        except Exception as ex:
            result = {'status': 'error', 'error': str(ex)}
        exec_time = time.time() - t1
        print(f'  Turn {turn}: {tool}(...) LLM {gen_time:.1f}s + tool {exec_time:.1f}s')
        # collect interesting fields
        if tool == 'run_flood_detection':
            collected['detection'] = result
            collected['mask_path'] = result.get('mask_path')
            collected['confidence'] = round(result.get('mean_confidence', 0) * 100, 1)
            collected['flood_fraction'] = result.get('flood_fraction_of_valid')
        elif tool == 'calculate_area_km2':
            collected['area_km2'] = result.get('area_km2')
        elif tool == 'get_tile_location':
            collected['location'] = result
            collected['region'] = result.get('region')
            collected['center_lat'] = result.get('center_lat')
            collected['center_lon'] = result.get('center_lon')
            collected['bbox_latlon'] = result.get('bbox_latlon')
        elif tool == 'find_populated_places':
            collected['places'] = result.get('places', [])
            collected['place_count'] = result.get('place_count', 0)
        elif tool == 'estimate_severity':
            collected['severity_score'] = result.get('severity_score')
            collected['severity_level'] = result.get('severity_level')
        elif tool == 'get_event_context':
            collected['event_info'] = result
        elif tool == 'generate_flood_map':
            collected['map_path'] = result.get('map_path')
        elif tool == 'visualize_flood_overlay':
            collected['viz_path'] = result.get('visualization_path')
            collected['flood_pct'] = result.get('flood_pct')
        elif tool == 'generate_dashboard':
            collected['dashboard_path'] = result.get('dashboard_path')
        messages.append({'role': 'assistant', 'content': text})
        # trim tool result for LLM context (esp. dashboard HTML)
        brief_result = {k: v for k, v in result.items() if k != 'dashboard_html' and not (isinstance(v, str) and len(v) > 500)}
        messages.append({'role': 'user', 'content': f'Tool result: {json.dumps(brief_result)[:800]}'})
    # Post-agent: ensure all outputs exist (fill missing tools)
    print(f'  post-agent: backfilling any missing outputs...')
    if 'detection' not in collected:
        collected['detection'] = run_flood_detection(tile_id); collected['mask_path'] = collected['detection'].get('mask_path')
        collected['confidence'] = round(collected['detection'].get('mean_confidence', 0) * 100, 1)
        collected['flood_fraction'] = collected['detection'].get('flood_fraction_of_valid')
    if 'area_km2' not in collected:
        collected['area_km2'] = calculate_area_km2(collected['mask_path']).get('area_km2')
    if 'location' not in collected:
        loc = get_tile_location(tile_id); collected['location'] = loc
        collected['region'] = loc['region']; collected['center_lat'] = loc['center_lat']
        collected['center_lon'] = loc['center_lon']; collected['bbox_latlon'] = loc['bbox_latlon']
    if 'places' not in collected:
        pl = find_populated_places(collected['bbox_latlon']); collected['places'] = pl.get('places', [])
        collected['place_count'] = pl.get('place_count', 0)
    if 'severity_score' not in collected:
        sv = estimate_severity(collected['area_km2'], collected['place_count'], collected['detection'].get('mean_confidence', 0))
        collected['severity_score'] = sv['severity_score']; collected['severity_level'] = sv['severity_level']
    if 'event_info' not in collected:
        collected['event_info'] = get_event_context(collected['region'])
    if 'map_path' not in collected:
        mp = generate_flood_map(tile_id, collected['bbox_latlon'], collected.get('flood_fraction', 0), collected['severity_level'])
        collected['map_path'] = mp['map_path']
    if 'viz_path' not in collected:
        vz = visualize_flood_overlay(tile_id); collected['viz_path'] = vz['visualization_path']
        collected['flood_pct'] = vz['flood_pct']
    if 'dashboard_path' not in collected:
        dash = generate_dashboard(tile_id, collected); collected['dashboard_path'] = dash['dashboard_path']
    # Always generate the combined report page
    rep = generate_report_page(tile_id, collected)
    collected['report_path'] = rep['report_path']
    briefing = synthesize_briefing(tile_id, collected)
    print('\n--- BRIEFING ---')
    print(briefing)
    print('--- END BRIEFING ---\n')
    return collected

# ---------- Rank tiles ----------
print('Ranking tiles by ground truth flood coverage...')
gt_rankings = []
for gt_path in sorted(MASK_DIR.glob('*_LabelHand.tif')):
    tid = gt_path.stem.replace('_LabelHand', '')
    with rasterio.open(gt_path) as src:
        gt = src.read(1)
    valid = (gt >= 0)
    if valid.sum() < 0.5 * gt.size:
        continue
    gt_rankings.append({'tile_id': tid, 'gt_flood_km2': float((gt == 1).sum()) * 100 / 1e6})
gt_rankings.sort(key=lambda x: x['gt_flood_km2'], reverse=True)

severe = gt_rankings[0]
# MODERATE: aim for 2-8 km² range -> area_score 3-4 -> score 3-4 -> MODERATE
moderate_cands = [r for r in gt_rankings if 2.0 <= r['gt_flood_km2'] <= 8.0]
medium = moderate_cands[0] if moderate_cands else gt_rankings[len(gt_rankings) // 4]
# LOW: aim for 0.1-0.5 km² -> area_score 1 -> score 1 -> LOW
low_cands = [r for r in gt_rankings if 0.1 <= r['gt_flood_km2'] <= 0.5]
low = low_cands[-1] if low_cands else [r for r in gt_rankings if r['gt_flood_km2'] > 0][-1]
print(f"SEVERE: {severe['tile_id']} - {severe['gt_flood_km2']:.2f} km2")
print(f"MEDIUM: {medium['tile_id']} - {medium['gt_flood_km2']:.2f} km2")
print(f"LOW:    {low['tile_id']} - {low['gt_flood_km2']:.2f} km2\n")

# ---------- Run all 3 scenarios ----------
all_results = {}
for label, tile in [('SEVERE', severe['tile_id']), ('MEDIUM', medium['tile_id']), ('LOW', low['tile_id'])]:
    print(f'\n{"#"*70}\n# SCENARIO: {label}  -- tile {tile}\n{"#"*70}')
    t0 = time.time()
    all_results[label] = run_agent(tile, max_turns=14, max_invalid=2)
    print(f'[{label}] total {time.time()-t0:.1f}s')

print('\n\n========= FINAL OUTPUTS =========')
for label, r in all_results.items():
    print(f'\n{label}: {r["tile_id"]}')
    print(f'  report:    {r.get("report_path")}')
    print(f'  map:       {r.get("map_path")}')
    print(f'  dashboard: {r.get("dashboard_path")}')
    print(f'  overlay:   {r.get("viz_path")}')
    print(f'  severity:  {r.get("severity_level")} ({r.get("severity_score")}/10)')
    print(f'  area:      {r.get("area_km2")} km2')

# Save index page listing all reports
index_html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Flood Reports Index</title>
<style>body{font-family:Arial;max-width:800px;margin:40px auto;padding:0 20px;}
h1{color:#1A3A5C;}
.card{background:#fff;padding:16px 20px;margin:12px 0;border-radius:8px;border-left:4px solid #2B579A;box-shadow:0 1px 3px rgba(0,0,0,0.08);}
.sev-HIGH,.sev-CRITICAL{border-left-color:#CC3333;} .sev-MODERATE{border-left-color:#D4880F;} .sev-LOW{border-left-color:#2E8B6A;}
a{color:#2B579A;font-weight:bold;text-decoration:none;} a:hover{text-decoration:underline;}</style></head><body>
<h1>Flood Assessment Reports</h1><p>Generated """ + datetime.now().strftime('%Y-%m-%d %H:%M') + """</p>"""
for label, r in all_results.items():
    sev = r.get('severity_level', '?')
    report_rel = f"reports/{r['tile_id']}_report.html"
    index_html += f"""<div class="card sev-{sev}">
<h3>{label}: {r['tile_id']}</h3>
<p>Region: <b>{r.get('region', '')}</b> | Area: <b>{r.get('area_km2', '?')} km&sup2;</b> | Severity: <b>{sev} ({r.get('severity_score', '?')}/10)</b> | Confidence: <b>{r.get('confidence', '?')}%</b></p>
<p><a href="{report_rel}">Open full report &rarr;</a></p></div>"""
index_html += "</body></html>"
(OUTPUT_DIR / 'index.html').write_text(index_html, encoding='utf-8')
print(f'\n>> Index page: {OUTPUT_DIR / "index.html"} (open this to see all 3 scenarios)')

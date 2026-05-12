"""Agentic behavior test using Ollama's native function calling.

Runs 5 different queries against one tile, each needing a different subset of tools.
Goal: prove the agent picks only the tools needed, not the full 9-step workflow.
"""
import json, time, requests
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
from rasterio.warp import transform_bounds
from pathlib import Path
import ollama
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import folium
from folium.plugins import MiniMap
from datetime import datetime

# --- paths ---
DATA_ROOT = Path(r'C:\Users\Samer\Desktop\Dataset\sen1floods11_s2')
S2_DIR, S1_DIR, MASK_DIR = DATA_ROOT / 'S2Hand', DATA_ROOT / 'S1Hand', DATA_ROOT / 'LabelHand'
CHECKPOINT_PATH = r'C:\Users\Samer\Downloads\att_fold1.pth'
OUTPUT_DIR = Path(r'C:\Users\Samer\agentic_v2_outputs')
(OUTPUT_DIR / 'visualizations').mkdir(exist_ok=True, parents=True)
(OUTPUT_DIR / 'maps').mkdir(exist_ok=True)
(OUTPUT_DIR / 'reports').mkdir(exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OLLAMA_MODEL = 'qwen2.5:7b'

# --- model ---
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
    def forward(self, x):
        x, _ = self.spectral_att(x)
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        g4 = self.up4(b); d4 = self.dec4(torch.cat([g4, self.ag4(e4, g4)], dim=1))
        g3 = self.up3(d4); d3 = self.dec3(torch.cat([g3, self.ag3(e3, g3)], dim=1))
        g2 = self.up2(d3); d2 = self.dec2(torch.cat([g2, self.ag2(e2, g2)], dim=1))
        g1 = self.up1(d2); d1 = self.dec1(torch.cat([g1, self.ag1(e1, g1)], dim=1))
        return self.out(d1)

flood_model = AttUNetGN(in_channels=13).to(device)
flood_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
flood_model.eval()
S2_MEAN = np.array([1023.0, 990.0, 829.0, 861.0, 1175.0, 1892.0, 2163.0, 2137.0, 2321.0, 590.0, 18.0, 1928.0, 1216.0], dtype=np.float32)
S2_STD  = np.array([880.0, 720.0, 690.0, 870.0, 750.0, 1050.0, 1270.0, 1260.0, 1300.0, 390.0, 32.0, 1100.0, 920.0], dtype=np.float32)

FLOOD_EVENTS = {
    'Bolivia': {'event': 'Bolivia Flooding', 'date': 'February-March 2018', 'description': "Severe flooding along Bolivia's Mamore and Beni rivers."},
    'Ghana': {'event': 'Ghana Floods', 'date': 'September 2017', 'description': 'Seasonal flooding in northern Ghana.'},
    'India': {'event': 'India Monsoon Floods', 'date': 'July-August 2018', 'description': 'Kerala worst flooding in nearly a century.'},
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

# --- tools (stateless) ---
def run_flood_detection(tile_id):
    try:
        s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
        gt_path = list(MASK_DIR.glob(f'{tile_id}*'))[0]
    except IndexError:
        return {'error': f'Tile {tile_id} not found'}
    with rasterio.open(s2_path) as src:
        s2 = src.read().astype(np.float32); profile = src.profile.copy()
    with rasterio.open(gt_path) as src:
        gt = src.read(1)
    img = s2; img[~np.isfinite(img)] = 0.0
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
    fpx = int(pred_mask.sum()); vpx = int(valid.sum())
    return {
        'tile_id': tile_id, 'mask_path': mask_path,
        'flood_pixels': fpx, 'valid_pixels': vpx,
        'flood_fraction': round(fpx / max(vpx, 1), 4),
        'mean_confidence': round(float(probs[pred_mask == 1].mean()) if fpx > 0 else 0.0, 4),
    }

def calculate_area_km2(mask_path):
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
    fpx = int((mask == 1).sum())
    return {'area_km2': round(fpx * 100 / 1_000_000, 2), 'flood_pixels': fpx}

def get_tile_location(tile_id):
    s2_path = list(S2_DIR.glob(f'{tile_id}*'))[0]
    with rasterio.open(s2_path) as src:
        bounds = src.bounds; crs = src.crs
    lon_min, lat_min, lon_max, lat_max = transform_bounds(crs, 'EPSG:4326', *bounds)
    return {'region': tile_id.split('_')[0],
            'bbox': [round(lat_min, 4), round(lon_min, 4), round(lat_max, 4), round(lon_max, 4)],
            'center_lat': round((lat_min + lat_max) / 2, 4),
            'center_lon': round((lon_min + lon_max) / 2, 4)}

def find_populated_places(bbox):
    lat_min, lon_min, lat_max, lon_max = bbox
    q = f'[out:json][timeout:10];(node["place"~"city|town|village"]({lat_min},{lon_min},{lat_max},{lon_max}););out body 15;'
    try:
        r = requests.post('https://overpass-api.de/api/interpreter', data={'data': q}, timeout=15)
        d = r.json()
        places = [{'name': el.get('tags', {}).get('name', 'Unknown'),
                   'type': el.get('tags', {}).get('place', ''),
                   'population': el.get('tags', {}).get('population', 'N/A')}
                  for el in d.get('elements', [])[:15]]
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
            'breakdown': {'area': a, 'population': p, 'confidence_penalty': c}}

def get_event_context(region):
    info = FLOOD_EVENTS.get(region)
    if info: return {'region': region, **info}
    for k, v in FLOOD_EVENTS.items():
        if k.lower().replace('_', '').replace('-', '') in region.lower().replace('_', '').replace('-', '') or \
           region.lower().replace('_', '').replace('-', '') in k.lower().replace('_', '').replace('-', ''):
            return {'region': k, **v}
    return {'region': region, 'message': 'No metadata'}

TOOLS = {'run_flood_detection': run_flood_detection, 'calculate_area_km2': calculate_area_km2,
         'get_tile_location': get_tile_location, 'find_populated_places': find_populated_places,
         'estimate_severity': estimate_severity, 'get_event_context': get_event_context}

# --- tool schemas for Ollama native function calling ---
TOOL_SCHEMAS = [
    {'type': 'function', 'function': {
        'name': 'run_flood_detection',
        'description': 'Run the flood-detection UNet on a satellite tile. Returns mask path and confidence.',
        'parameters': {'type': 'object', 'required': ['tile_id'],
                       'properties': {'tile_id': {'type': 'string', 'description': 'Tile identifier like Sri-Lanka_534068'}}}}},
    {'type': 'function', 'function': {
        'name': 'calculate_area_km2',
        'description': 'Convert a flood mask to area in km2. Takes the mask_path returned by run_flood_detection.',
        'parameters': {'type': 'object', 'required': ['mask_path'],
                       'properties': {'mask_path': {'type': 'string'}}}}},
    {'type': 'function', 'function': {
        'name': 'get_tile_location',
        'description': 'Get geographic location (lat/lon bbox, center, region) of a tile.',
        'parameters': {'type': 'object', 'required': ['tile_id'],
                       'properties': {'tile_id': {'type': 'string'}}}}},
    {'type': 'function', 'function': {
        'name': 'find_populated_places',
        'description': 'Find cities/towns/villages inside a bbox via OpenStreetMap.',
        'parameters': {'type': 'object', 'required': ['bbox'],
                       'properties': {'bbox': {'type': 'array', 'items': {'type': 'number'},
                                               'description': '[lat_min, lon_min, lat_max, lon_max]'}}}}},
    {'type': 'function', 'function': {
        'name': 'estimate_severity',
        'description': 'Score severity 1-10 from area, population exposure, and model confidence.',
        'parameters': {'type': 'object', 'required': ['area_km2', 'place_count', 'mean_confidence'],
                       'properties': {'area_km2': {'type': 'number'}, 'place_count': {'type': 'integer'},
                                      'mean_confidence': {'type': 'number'}}}}},
    {'type': 'function', 'function': {
        'name': 'get_event_context',
        'description': 'Look up historical flood event info for a region name.',
        'parameters': {'type': 'object', 'required': ['region'],
                       'properties': {'region': {'type': 'string'}}}}},
]

# --- agent using Ollama native function calling ---
def run_agent(user_query, max_turns=10):
    messages = [
        {'role': 'system', 'content': 'You are a flood assessment agent. Use the provided tools ONLY as needed to answer the user. Do not call tools that are not required. When you have enough information, reply with a concise natural-language answer.'},
        {'role': 'user', 'content': user_query},
    ]
    tools_called = []
    for turn in range(1, max_turns + 1):
        t0 = time.time()
        try:
            resp = ollama.chat(model=OLLAMA_MODEL, messages=messages, tools=TOOL_SCHEMAS,
                               options={'temperature': 0.1})
        except Exception as e:
            print(f'  turn {turn}: ollama error: {e}')
            return {'answer': f'agent error: {e}', 'tools_called': tools_called, 'turns': turn}
        gen = time.time() - t0
        msg = resp['message']
        tool_calls = msg.get('tool_calls') or []
        if not tool_calls:
            # final natural-language answer
            ans = (msg.get('content') or '').strip()
            print(f'  turn {turn}: FINAL ({gen:.1f}s): {ans[:200]}')
            return {'answer': ans, 'tools_called': tools_called, 'turns': turn}
        # execute each tool call
        messages.append(msg)
        for tc in tool_calls:
            fn = tc['function']['name']
            raw_args = tc['function'].get('arguments', {})
            args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args)
            tools_called.append(fn)
            t1 = time.time()
            try:
                result = TOOLS[fn](**args)
            except Exception as ex:
                result = {'error': str(ex)}
            print(f'  turn {turn}: {fn}({str(args)[:60]}) LLM {gen:.1f}s + tool {time.time()-t1:.1f}s')
            messages.append({'role': 'tool', 'content': json.dumps(result)[:1500], 'tool_name': fn})
    return {'answer': 'max_turns reached', 'tools_called': tools_called, 'turns': max_turns}

# --- test queries ---
TILE = 'Sri-Lanka_534068'
queries = [
    ('Q1_full',        f'Give me a complete flood assessment for tile {TILE} — area, severity, exposure, and historical context.'),
    ('Q2_area_only',   f'What is the flooded area in km2 for tile {TILE}?'),
    ('Q3_location',    f'Where is tile {TILE} located (latitude and longitude)?'),
    ('Q4_places',      f'Which populated places are inside tile {TILE}?'),
    ('Q5_history',     f'What historical flood event is associated with tile {TILE}?'),
    ('Q6_severity',    f'How severe is the flooding in tile {TILE}?'),
]

EXPECTED = {
    'Q1_full':      {'run_flood_detection', 'calculate_area_km2', 'get_tile_location', 'find_populated_places', 'estimate_severity', 'get_event_context'},
    'Q2_area_only': {'run_flood_detection', 'calculate_area_km2'},
    'Q3_location':  {'get_tile_location'},
    'Q4_places':    {'get_tile_location', 'find_populated_places'},
    'Q5_history':   {'get_event_context'},  # could also call location first for region
    'Q6_severity':  {'run_flood_detection', 'calculate_area_km2', 'estimate_severity'},  # needs area + confidence + place_count ideally
}

print(f'\n{"="*70}\nAGENTIC BEHAVIOR TEST - {OLLAMA_MODEL} on {device}\n{"="*70}')
print(f'Tile: {TILE}\n')

results = []
for name, q in queries:
    print(f'\n### {name}')
    print(f'Q: {q}')
    t0 = time.time()
    r = run_agent(q, max_turns=8)
    elapsed = time.time() - t0
    tools_set = set(r['tools_called'])
    expected = EXPECTED.get(name, set())
    missing = expected - tools_set
    extra = tools_set - expected
    print(f'  tools_called: {r["tools_called"]}')
    print(f'  turns: {r["turns"]} | elapsed: {elapsed:.1f}s')
    print(f'  expected: {sorted(expected)}')
    print(f'  missing:  {sorted(missing) if missing else "none"}')
    print(f'  extra:    {sorted(extra) if extra else "none"}')
    print(f'  answer:   {r["answer"][:300]}')
    results.append({'name': name, 'query': q, 'tools_called': r['tools_called'],
                    'turns': r['turns'], 'elapsed': round(elapsed, 1),
                    'expected': sorted(expected), 'missing': sorted(missing), 'extra': sorted(extra),
                    'answer': r['answer']})

# --- summary table ---
print(f'\n{"="*70}\nSUMMARY\n{"="*70}')
print(f"{'Query':<15} {'Expected':<5} {'Called':<5} {'Turns':<5} {'Time':<8} {'Match'}")
for r in results:
    match = 'OK' if not r['missing'] and not r['extra'] else ('PARTIAL' if not r['missing'] else 'INCOMPLETE')
    print(f"{r['name']:<15} {len(r['expected']):<5} {len(r['tools_called']):<5} {r['turns']:<5} {r['elapsed']:<8.1f} {match}")

# save summary as JSON
summary_path = OUTPUT_DIR / 'reports' / 'agentic_test_summary.json'
summary_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
print(f'\nSummary saved: {summary_path}')

# save summary as HTML
html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Agentic Test Report</title>
<style>body{{font-family:Arial;max-width:1100px;margin:30px auto;padding:0 20px;}}
table{{border-collapse:collapse;width:100%;margin:20px 0;}}
th,td{{border:1px solid #ddd;padding:10px;text-align:left;vertical-align:top;}}
th{{background:#1A3A5C;color:white;}}
.ok{{color:#2E8B6A;font-weight:bold;}} .partial{{color:#D4880F;font-weight:bold;}} .fail{{color:#CC3333;font-weight:bold;}}
code{{background:#f4f4f4;padding:2px 6px;border-radius:3px;font-size:12px;}}
.ans{{background:#fafafa;padding:8px;border-left:3px solid #2B579A;font-size:13px;white-space:pre-wrap;max-width:420px;}}
</style></head><body>
<h1>Agentic Behavior Test &mdash; {OLLAMA_MODEL}</h1>
<p>Tile: <code>{TILE}</code> &middot; Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<p>Goal: prove the agent picks only the tools needed for each query, not the full 6-tool workflow.</p>
<table><thead><tr><th>Query</th><th>Expected tools</th><th>Actually called</th><th>Turns</th><th>Time (s)</th><th>Match</th><th>Agent's answer</th></tr></thead><tbody>
"""
for r in results:
    status = 'ok' if not r['missing'] and not r['extra'] else ('partial' if not r['missing'] else 'fail')
    label = {'ok': 'OK', 'partial': 'EXTRA TOOLS', 'fail': 'MISSING TOOLS'}[status]
    html += f"""<tr>
<td><b>{r['name']}</b><br><small>{r['query']}</small></td>
<td>{', '.join(f'<code>{t}</code>' for t in r['expected'])}</td>
<td>{', '.join(f'<code>{t}</code>' for t in r['tools_called']) or '<i>none</i>'}</td>
<td>{r['turns']}</td><td>{r['elapsed']}</td>
<td class="{status}">{label}</td>
<td><div class="ans">{r['answer'][:400]}</div></td>
</tr>"""
html += "</tbody></table></body></html>"
(OUTPUT_DIR / 'reports' / 'agentic_test_report.html').write_text(html, encoding='utf-8')
print(f'HTML report:  {OUTPUT_DIR / "reports" / "agentic_test_report.html"}')

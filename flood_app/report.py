"""Premium report generator. Produces a polished single-page HTML report with:
- sidebar nav + scroll-spy
- real flood-mask overlay on Folium map (not just a bbox)
- animated metric counters
- confidence histogram (inline SVG)
- spectral attention bar (if provided)
- dark mode toggle
- PDF export button
- share-link button
"""
import base64, io, json, os
from datetime import datetime
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image
import folium
from folium.raster_layers import ImageOverlay
from folium.plugins import MiniMap, Fullscreen

from . import core

OUTPUT_DIR = core.OUTPUT_DIR


SEVERITY_ACCENT = {
    'LOW':      {'accent': '#14b8a6', 'soft': '#ccfbf1', 'label': 'Low risk'},
    'MODERATE': {'accent': '#f59e0b', 'soft': '#fef3c7', 'label': 'Moderate risk'},
    'HIGH':     {'accent': '#ef4444', 'soft': '#fee2e2', 'label': 'High risk'},
    'CRITICAL': {'accent': '#991b1b', 'soft': '#fecaca', 'label': 'Critical'},
}


def _mask_to_png_b64(mask_path, color=(37, 99, 235), alpha=160):
    """Turn a 0/1 GeoTIFF mask into a transparent RGBA PNG for folium overlay."""
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask == 1] = [*color, alpha]
    img = Image.fromarray(rgba, mode='RGBA')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode(), mask.shape


def build_map_html(tile_id, bbox_latlon, mask_path=None, severity_level='MODERATE'):
    """Folium map with real mask overlay (not just bbox)."""
    lat_min, lon_min, lat_max, lon_max = bbox_latlon
    cy, cx = (lat_min + lat_max) / 2, (lon_min + lon_max) / 2
    m = folium.Map(location=[cy, cx], zoom_start=12, tiles=None, control_scale=True,
                   zoom_control=True, prefer_canvas=True)
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri', name='Satellite').add_to(m)
    folium.TileLayer('OpenStreetMap', name='Street').add_to(m)
    if mask_path and os.path.exists(mask_path):
        b64, _ = _mask_to_png_b64(mask_path, color=(59, 130, 246), alpha=170)
        ImageOverlay(
            image=f'data:image/png;base64,{b64}',
            bounds=[[lat_min, lon_min], [lat_max, lon_max]],
            opacity=0.85, name='Flood prediction', interactive=True,
        ).add_to(m)
    accent = SEVERITY_ACCENT.get(severity_level, SEVERITY_ACCENT['MODERATE'])['accent']
    folium.Rectangle(
        bounds=[[lat_min, lon_min], [lat_max, lon_max]],
        color=accent, weight=2, fill=False, dash_array='4, 6',
        tooltip=f'{tile_id} — {severity_level}',
    ).add_to(m)
    folium.LayerControl(position='topright', collapsed=True).add_to(m)
    MiniMap(toggle_display=True).add_to(m)
    Fullscreen(position='topright').add_to(m)
    out = OUTPUT_DIR / 'maps' / f'{tile_id}_flood_map.html'
    m.save(str(out))
    return str(out)


def build_confidence_histogram_svg(prob_path, n_bins=20, width=520, height=160):
    """Inline SVG histogram of prediction probabilities."""
    if not prob_path or not os.path.exists(prob_path):
        return ''
    probs = np.load(prob_path).ravel()
    probs = probs[np.isfinite(probs)]
    if probs.size == 0:
        return ''
    counts, edges = np.histogram(probs, bins=n_bins, range=(0.0, 1.0))
    counts_log = np.log1p(counts)
    max_c = counts_log.max() if counts_log.max() > 0 else 1
    bar_w = (width - 60) / n_bins
    bars = []
    for i, c in enumerate(counts_log):
        h = (c / max_c) * (height - 30)
        x = 40 + i * bar_w
        y = height - 20 - h
        col = '#64748b' if (edges[i] + edges[i + 1]) / 2 < 0.5 else '#3b82f6'
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 2:.1f}" height="{h:.1f}" fill="{col}" rx="1" ry="1"/>')
    # axis ticks
    ticks = []
    for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xp = 40 + v * (width - 60)
        ticks.append(f'<line x1="{xp:.1f}" y1="{height-20}" x2="{xp:.1f}" y2="{height-16}" stroke="#94a3b8" stroke-width="1"/>')
        ticks.append(f'<text x="{xp:.1f}" y="{height-4}" text-anchor="middle" font-size="10" fill="#64748b">{v:.2f}</text>')
    # threshold line at 0.5
    x50 = 40 + 0.5 * (width - 60)
    ticks.append(f'<line x1="{x50:.1f}" y1="10" x2="{x50:.1f}" y2="{height-20}" stroke="#ef4444" stroke-width="1" stroke-dasharray="3,3"/>')
    ticks.append(f'<text x="{x50 + 4:.1f}" y="20" font-size="10" fill="#ef4444">thr=0.5</text>')
    return f'''<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:{width}px;height:auto">
<text x="40" y="14" font-size="11" fill="#64748b">log(count)</text>
{''.join(bars)}
{''.join(ticks)}
<text x="{width//2}" y="{height}" text-anchor="middle" font-size="10" fill="#64748b">prediction probability</text>
</svg>'''


def build_band_chart_svg(weights, band_names, width=520, height=180):
    """Inline SVG for spectral attention weights."""
    if weights is None or len(weights) == 0:
        return ''
    weights = np.asarray(weights).ravel()
    max_w = weights.max() if weights.max() > 0 else 1
    n = len(weights)
    bar_w = (width - 60) / n
    bars = []
    for i, w in enumerate(weights):
        h = (w / max_w) * (height - 40)
        x = 40 + i * bar_w
        y = height - 30 - h
        col = '#f59e0b' if i >= 13 else '#3b82f6'
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 2:.1f}" height="{h:.1f}" fill="{col}" rx="1"/>')
        bars.append(f'<text x="{x + bar_w/2:.1f}" y="{height - 16}" text-anchor="middle" font-size="9" fill="#475569">{band_names[i] if i < len(band_names) else str(i)}</text>')
    return f'''<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:{width}px;height:auto">
<text x="40" y="16" font-size="11" fill="#64748b">Spectral attention weight (per band)</text>
{''.join(bars)}
</svg>'''


_CSS = '''
:root, [data-theme="dark"] {
  --bg: #07091A;
  --surface: #0E1325;
  --surface-2: #141A30;
  --border: #1F2A45;
  --border-strong: #2A3859;
  --muted: #141A30;
  --text: #E8ECF1;
  --text-soft: #B7C0CD;
  --text-dim: #7B8696;
  --accent: #22D3EE;
  --accent-soft: rgba(34,211,238,0.12);
  --accent-glow: rgba(34,211,238,0.30);
  --severity-accent: __ACCENT__;
  --severity-soft: __SOFT__;
  --radius-sm: 6px;
  --radius: 10px;
  --radius-lg: 14px;
  --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
  --shadow: 0 6px 18px -4px rgba(0,0,0,0.40), 0 1px 2px rgba(0,0,0,0.20);
  --shadow-lg: 0 24px 48px -12px rgba(0,0,0,0.55);
  --font: 'Inter', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
  --serif: 'Inter', sans-serif;
  --mono: 'JetBrains Mono', 'SF Mono', Menlo, monospace;
  --eyebrow-track: 0.18em;
}
[data-theme="light"] {
  --bg: #FAFAF9;
  --surface: #FFFFFF;
  --surface-2: #F4F4F2;
  --border: #E5E5E0;
  --border-strong: #D4D4CE;
  --muted: #F4F4F2;
  --text: #18181B;
  --text-soft: #52525B;
  --text-dim: #A1A1AA;
  --accent: #0891B2;
  --accent-soft: rgba(8,145,178,0.10);
  --accent-glow: rgba(8,145,178,0.20);
  --shadow-sm: 0 1px 2px rgba(15,23,42,0.04);
  --shadow: 0 4px 12px -2px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
  --shadow-lg: 0 12px 32px -8px rgba(15,23,42,0.12), 0 1px 2px rgba(15,23,42,0.04);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  font-family: var(--font);
  color: var(--text);
  background: var(--bg);
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
.layout { display: grid; grid-template-columns: 260px minmax(0, 1fr); min-height: 100vh; }
nav.sidebar {
  position: sticky; top: 0; height: 100vh;
  background: var(--surface);
  border-right: 1px solid var(--border);
  padding: 28px 22px;
  display: flex; flex-direction: column; gap: 4px;
  overflow-y: auto;
}
nav.sidebar .brand { font-size: 15px; font-weight: 700; letter-spacing: -0.01em; color: var(--text); margin-bottom: 2px; }
nav.sidebar .brand-sub { font-size: 12px; color: var(--text-dim); margin-bottom: 22px; }
nav.sidebar a {
  color: var(--text-soft); text-decoration: none; font-size: 13.5px;
  padding: 8px 12px; border-radius: var(--radius-sm);
  display: flex; align-items: center; gap: 10px;
  transition: background 0.12s, color 0.12s;
}
nav.sidebar a:hover { background: var(--muted); color: var(--text); }
nav.sidebar a.active { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
nav.sidebar .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; opacity: 0.5; }
nav.sidebar a.active .dot { opacity: 1; }
nav.sidebar .group-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-dim); margin: 18px 12px 6px; }

main.content { min-width: 0; padding: 40px 56px 80px; max-width: 1080px; width: 100%; }
section { padding-top: 32px; margin-top: -8px; scroll-margin-top: 24px; }
h1 { font-size: 30px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; }
h2 { font-size: 22px; font-weight: 650; letter-spacing: -0.015em; margin-bottom: 14px; }
h3 { font-size: 14px; font-weight: 600; color: var(--text-soft); letter-spacing: 0.02em; text-transform: uppercase; margin-bottom: 8px; }
p { color: var(--text-soft); font-size: 14.5px; }

.hero {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius-lg); padding: 36px 40px 32px;
  box-shadow: var(--shadow); margin-bottom: 24px;
  position: relative; overflow: hidden;
}
.hero::before {
  content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, var(--severity-accent), transparent 70%);
}
/* BATHYMETRIC DEPTH CONTOURS — signature visual */
.hero::after {
  content: ''; position: absolute; right: -80px; bottom: -80px; width: 380px; height: 380px;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='380' height='380' viewBox='0 0 380 380'><g fill='none' stroke='%230891B2' stroke-width='0.8' opacity='0.20'><circle cx='190' cy='190' r='35'/><circle cx='190' cy='190' r='65'/><circle cx='190' cy='190' r='100'/><circle cx='190' cy='190' r='140'/><circle cx='190' cy='190' r='185'/></g></svg>");
  background-repeat: no-repeat; pointer-events: none; opacity: 0.85; z-index: 0;
}
.hero > * { position: relative; z-index: 1; }
/* COORDINATE BADGE — chart waypoint marker (square, not pill) */
.coord-badge {
  display: inline-flex; align-items: center; gap: 8px;
  font-family: var(--mono); font-size: 11px; color: var(--text-soft);
  background: var(--muted); border: 1px solid var(--border); border-left: 3px solid var(--accent);
  padding: 5px 12px; border-radius: var(--radius-sm); letter-spacing: 0.06em;
  margin-bottom: 14px; text-transform: uppercase; font-weight: 500;
}
.coord-badge::before { content: '⊕'; color: var(--accent); font-size: 13px; line-height: 1; }
/* SOUNDING-LIVE INDICATOR — pulsing dot, top-right */
.sat-pulse {
  position: absolute; top: 24px; right: 28px; z-index: 2;
  display: flex; align-items: center; gap: 8px;
  font-family: var(--mono); font-size: 10px; color: var(--text-dim);
  letter-spacing: 0.10em; text-transform: uppercase; font-weight: 500;
}
.sat-pulse .dot {
  width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
  position: relative;
}
.sat-pulse .dot::after {
  content: ''; position: absolute; inset: -3px; border-radius: 50%;
  border: 1.5px solid var(--accent); animation: sat-ping 2.5s ease-out infinite;
}
@keyframes sat-ping { 0% { opacity: 0.7; transform: scale(0.8); } 80%, 100% { opacity: 0; transform: scale(2.2); } }
/* SURVEY MONOGRAM */
.ops-monogram {
  font-family: var(--mono); font-size: 10px; font-weight: 500;
  color: var(--text-dim); letter-spacing: 0.22em; text-transform: uppercase;
  margin-bottom: 10px; display: inline-flex; align-items: center; gap: 10px;
}
.ops-monogram::before, .ops-monogram::after {
  content: ''; display: inline-block; width: 28px; height: 1px;
  background: var(--text-dim); opacity: 0.6;
}
.hero .meta { display: flex; gap: 8px; align-items: center; margin-bottom: 14px; }
.hero .chip { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--muted); color: var(--text-soft); }
.hero .chip.sev { background: var(--severity-soft); color: var(--severity-accent); font-weight: 600; }
.hero h1 { margin-bottom: 6px; }
.hero .tile-id { font-family: var(--mono); font-size: 16px; color: var(--text-soft); }

.metrics-grid {
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 22px;
}
.metric {
  background: var(--muted); border-radius: var(--radius);
  padding: 14px 16px; border: 1px solid var(--border);
}
.metric .label { font-family: var(--mono); font-size: 10.5px; font-weight: 500; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.10em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.metric .value { font-size: 26px; font-weight: 700; letter-spacing: -0.02em; margin-top: 4px; color: var(--text); }
.metric .unit { font-size: 14px; color: var(--text-dim); font-weight: 500; margin-left: 2px; }
.metric.severity .value { color: var(--severity-accent); }

.severity-bar { height: 6px; background: var(--muted); border-radius: 3px; overflow: hidden; margin-top: 16px; }
.severity-bar > div { height: 100%; background: var(--severity-accent); border-radius: 3px; transition: width 0.8s cubic-bezier(.2,.8,.2,1); }

.card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 24px; margin-bottom: 20px;
  box-shadow: var(--shadow-sm);
}
.card.pad-0 { padding: 0; overflow: hidden; }
.card.pad-0 .card-inner { padding: 20px 24px 14px; }
.card h2 { margin-bottom: 6px; }
.card .desc { font-size: 13.5px; color: var(--text-dim); margin-bottom: 18px; }

iframe.map { width: 100%; height: 460px; border: 0; display: block; background: var(--muted); }
img.overlay { width: 100%; border-radius: var(--radius); display: block; }

.event-card {
  background: var(--accent-soft); border-left: 4px solid var(--accent);
  padding: 14px 18px; border-radius: var(--radius-sm);
}
.event-card .ev-title { font-weight: 600; color: var(--text); margin-bottom: 2px; }
.event-card .ev-meta { font-size: 12px; color: var(--text-soft); margin-bottom: 6px; }
.event-card .ev-desc { font-size: 13.5px; color: var(--text-soft); }

ul.places { list-style: none; display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 8px; margin-top: 8px; }
ul.places li { padding: 10px 12px; background: var(--muted); border-radius: var(--radius-sm); font-size: 13px; color: var(--text-soft); }
ul.places li .name { font-weight: 600; color: var(--text); }
ul.places li.empty { font-style: italic; color: var(--text-dim); }

pre.report {
  font-family: var(--mono); font-size: 13px; line-height: 1.6;
  white-space: pre-wrap; color: var(--text-soft);
  background: var(--muted); padding: 18px 20px; border-radius: var(--radius);
  border-left: 3px solid var(--accent); max-height: 520px; overflow-y: auto;
}

.actions-pill {
  position: fixed; top: 24px; right: 24px; z-index: 10;
  display: inline-flex; gap: 4px; background: var(--surface);
  border: 1px solid var(--border); border-radius: 999px;
  padding: 4px; box-shadow: var(--shadow-lg);
}
.actions-pill button {
  border: 0; background: transparent; color: var(--text-soft);
  font-family: var(--font); font-size: 13px; font-weight: 500;
  padding: 8px 14px; border-radius: 999px; cursor: pointer;
  display: inline-flex; align-items: center; gap: 6px;
  transition: background 0.12s, color 0.12s;
}
.actions-pill button:hover { background: var(--muted); color: var(--text); }
.actions-pill button svg { width: 14px; height: 14px; }

.chart-wrap { background: var(--muted); border-radius: var(--radius); padding: 16px; }

footer { color: var(--text-dim); font-size: 12px; margin-top: 40px; padding-top: 18px; border-top: 1px solid var(--border); display: flex; justify-content: space-between; }

/* Print */
@media print {
  @page { margin: 14mm; }
  .actions-pill, nav.sidebar { display: none !important; }
  main.content { padding: 0; max-width: 100% !important; }
  .card { page-break-inside: avoid; box-shadow: none; border: 1px solid #ccc; }
  .hero { box-shadow: none; border: 1px solid #ccc; }
  iframe.map { display: none; }
  body { background: white; color: black; }
}

/* Responsive */
@media (max-width: 900px) {
  .layout { grid-template-columns: 1fr; }
  nav.sidebar { position: relative; height: auto; border-right: 0; border-bottom: 1px solid var(--border); }
  main.content { padding: 24px 20px 60px; }
  .metrics-grid { grid-template-columns: repeat(2, 1fr); }
}
'''

_JS = '''
// Scroll-spy
const links = document.querySelectorAll('nav.sidebar a');
const sections = Array.from(links).map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
const io = new IntersectionObserver((entries) => {
  entries.forEach(e => {
    if (e.isIntersecting) {
      links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + e.target.id));
    }
  });
}, { rootMargin: '-30% 0px -60% 0px', threshold: 0 });
sections.forEach(s => io.observe(s));

// Animated counters
document.querySelectorAll('[data-count]').forEach(el => {
  const target = parseFloat(el.dataset.count);
  const decimals = parseInt(el.dataset.decimals || '0');
  if (isNaN(target)) return;
  const duration = 900;
  const start = performance.now();
  const from = 0;
  function tick(now) {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const v = from + (target - from) * eased;
    el.textContent = decimals ? v.toFixed(decimals) : Math.round(v).toString();
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
});

// Severity bar
const sb = document.querySelector('.severity-bar > div');
if (sb) {
  const w = sb.dataset.pct || '0';
  requestAnimationFrame(() => { sb.style.width = w + '%'; });
}

// Theme — read shared key set by the parent app, default dark
const THEME_KEY = 'hydrosense-theme';
function setTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  try { localStorage.setItem(THEME_KEY, t); } catch (e) {}
  const btn = document.getElementById('theme-toggle');
  if (btn) btn.querySelector('.label').textContent = t === 'dark' ? 'Light' : 'Dark';
}
(function(){
  let t = 'dark';
  try { t = localStorage.getItem(THEME_KEY) || 'dark'; } catch (e) {}
  setTheme(t);
})();
document.getElementById('theme-toggle')?.addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  setTheme(cur === 'dark' ? 'light' : 'dark');
});
// React to parent storage updates
window.addEventListener('storage', (e) => { if (e.key === THEME_KEY && e.newValue) setTheme(e.newValue); });

// Copy share link
document.getElementById('share-btn')?.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(window.location.href);
    const lbl = document.getElementById('share-btn').querySelector('.label');
    const prev = lbl.textContent; lbl.textContent = 'Copied';
    setTimeout(() => { lbl.textContent = prev; }, 1200);
  } catch (e) {}
});

// Print
document.getElementById('print-btn')?.addEventListener('click', () => window.print());
'''


_ICON_THEME = '''<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>'''
_ICON_SHARE = '''<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8"/><polyline points="16 6 12 2 8 6"/><line x1="12" y1="2" x2="12" y2="15"/></svg>'''
_ICON_PRINT = '''<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>'''


def generate_report_page(tile_id, r, band_weights=None, band_names=None, serve_url=None):
    """r is a dict with all collected outputs. Returns the report path.

    serve_url: optional fn(abs_path) -> url. If provided, map/overlay assets are referenced
               via that URL (e.g. Gradio's /gradio_api/file=... route). Default: relative paths.
    """
    severity = r.get('severity_level', 'MODERATE')
    sev = SEVERITY_ACCENT.get(severity, SEVERITY_ACCENT['MODERATE'])

    # Build the folium map with real mask overlay
    map_rel = ''
    map_abs = None
    if r.get('bbox_latlon'):
        map_abs = build_map_html(tile_id, r['bbox_latlon'], r.get('mask_path'), severity)
        map_rel = serve_url(map_abs) if serve_url else f'../maps/{os.path.basename(map_abs)}'

    overlay_abs = str(OUTPUT_DIR / 'visualizations' / f'{tile_id}_overlay.png')
    overlay_exists = os.path.exists(overlay_abs)
    overlay_rel = serve_url(overlay_abs) if (serve_url and overlay_exists) else f'../visualizations/{tile_id}_overlay.png'

    # Metrics
    area = r.get('area_km2', 0) or 0
    sev_score = r.get('severity_score', 0) or 0
    conf = r.get('confidence', 0) or 0
    tile_pct = r.get('flood_pct') or (round((r.get('flood_fraction') or 0) * 100, 1))

    # Event card
    ei = r.get('event_info') or {}
    event_html = ''
    if ei.get('status') == 'found':
        event_html = f'''
<div class="event-card">
  <div class="ev-title">{ei.get("event", "Historical flood event")}</div>
  <div class="ev-meta">{ei.get("date", "")}</div>
  <div class="ev-desc">{ei.get("description", "")}</div>
</div>'''

    # Exposure list
    places = r.get('places') or []
    if places:
        places_html = '<ul class="places">' + ''.join(
            f'<li><div class="name">{p["name"]}</div>{p.get("type", "")} &middot; pop: {p.get("population", "N/A")}</li>'
            for p in places
        ) + '</ul>'
    else:
        places_html = '<ul class="places"><li class="empty">No registered settlements within tile bounds</li></ul>'

    # Briefing
    briefing = core.synthesize_briefing(tile_id, r)

    # Extra analytics
    conf_svg = build_confidence_histogram_svg(r.get('prob_path'))
    band_svg = build_band_chart_svg(band_weights, band_names or [f'B{i+1}' for i in range(13)] + ['VV', 'VH']) if band_weights is not None else ''
    band_block = f'<h3 style="margin-top:20px">Spectral attention</h3><div class="chart-wrap">{band_svg}</div>' if band_svg else ''
    conf_block = conf_svg or '<p style="color:var(--text-dim)">Probability distribution unavailable.</p>'
    event_block = event_html or '<p style="color:var(--text-dim)">No historical event metadata available.</p>'
    map_block = f'<iframe class="map" src="{map_rel}"></iframe>' if map_rel else '<p style="padding:24px;color:var(--text-dim)">Map unavailable &mdash; no bbox found.</p>'
    overlay_block = f'<img class="overlay" src="{overlay_rel}" alt="RGB / GT / Prediction"/>' if overlay_exists else '<p style="color:var(--text-dim)">Overlay not yet generated for this tile.</p>'

    # CSS with severity accent injected
    css = _CSS.replace('__ACCENT__', sev['accent']).replace('__SOFT__', sev['soft'])

    # Coordinate badge text (Felt-style identity marker)
    cy_lat = r.get('center_lat')
    cx_lon = r.get('center_lon')
    if cy_lat is not None and cx_lon is not None:
        ns = 'N' if cy_lat >= 0 else 'S'
        ew = 'E' if cx_lon >= 0 else 'W'
        coord_text = f'{abs(cy_lat):.3f}°{ns}, {abs(cx_lon):.3f}°{ew}'
    else:
        coord_text = 'Coordinates unresolved'

    # Model used (footer + ops-monogram subtitle)
    model_used = r.get('model_used', 'AttUNetGN')
    pass_label = '15-CHANNEL S2+S1 FUSION' if 'fusion' in model_used.lower() or 'S2+S1' in model_used else '13-CHANNEL S2 OPTICAL'
    sat_time = datetime.now().strftime('%H:%M UTC')

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Flood Report — {tile_id}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Serif:ital,wght@0,500;1,400&display=swap">
<style>{css}</style>
</head>
<body>

<div class="actions-pill">
  <button id="theme-toggle" title="Toggle theme">{_ICON_THEME}<span class="label">Dark</span></button>
  <button id="share-btn" title="Copy link">{_ICON_SHARE}<span class="label">Share</span></button>
  <button id="print-btn" title="Print / export PDF">{_ICON_PRINT}<span class="label">PDF</span></button>
</div>

<div class="layout">
  <nav class="sidebar">
    <div class="brand">Flood Assessment</div>
    <div class="brand-sub">{tile_id}</div>
    <div class="group-label">Report</div>
    <a href="#overview"><span class="dot"></span>Overview</a>
    <a href="#map"><span class="dot"></span>Interactive map</a>
    <a href="#overlay"><span class="dot"></span>Satellite overlay</a>
    <a href="#exposure"><span class="dot"></span>Exposure</a>
    <a href="#history"><span class="dot"></span>Historical context</a>
    <a href="#analytics"><span class="dot"></span>Analytics</a>
    <a href="#briefing"><span class="dot"></span>Full briefing</a>
  </nav>

  <main class="content">
    <section id="overview">
      <div class="hero">
        <div class="sat-pulse"><span class="dot"></span><span>SOUNDING {sat_time} &middot; {pass_label}</span></div>
        <div class="ops-monogram">Hydrographic Survey &middot; Bulletin 001</div>
        <div class="coord-badge">{coord_text}</div>
        <div class="meta">
          <span class="chip">{r.get("region", "Unknown")}</span>
          <span class="chip sev">{sev["label"]} &middot; {sev_score}/10</span>
          <span class="chip">Filed {datetime.now().strftime("%Y-%m-%d %H:%M")}</span>
        </div>
        <h1>Flood Inundation Survey</h1>
        <div class="tile-id">{tile_id}</div>

        <div class="metrics-grid">
          <div class="metric"><div class="label">Inundated area</div>
            <div class="value"><span data-count="{area}" data-decimals="2">0.00</span><span class="unit"> km²</span></div>
          </div>
          <div class="metric severity"><div class="label">Severity</div>
            <div class="value"><span data-count="{sev_score}">0</span><span class="unit">/10</span></div>
          </div>
          <div class="metric"><div class="label">Confidence</div>
            <div class="value"><span data-count="{conf}" data-decimals="1">0</span><span class="unit">%</span></div>
          </div>
          <div class="metric"><div class="label">Coverage</div>
            <div class="value"><span data-count="{tile_pct}" data-decimals="1">0</span><span class="unit">%</span></div>
          </div>
        </div>
        <div class="severity-bar"><div data-pct="{sev_score*10}"></div></div>
      </div>
    </section>

    <section id="map">
      <div class="card pad-0">
        <div class="card-inner">
          <h2>Interactive map</h2>
          <div class="desc">Satellite imagery with the predicted flood mask overlaid in blue. Zoom / pan / toggle layers.</div>
        </div>
        {map_block}
      </div>
    </section>

    <section id="overlay">
      <div class="card">
        <h2>Satellite overlay</h2>
        <div class="desc">Three-panel comparison: RGB with flood overlay, ground truth (if available), and model prediction.</div>
        {overlay_block}
      </div>
    </section>

    <section id="exposure">
      <div class="card">
        <h2>Exposure</h2>
        <div class="desc">Populated places (cities / towns / villages) registered in OpenStreetMap inside the tile footprint.</div>
        {places_html}
      </div>
    </section>

    <section id="history">
      <div class="card">
        <h2>Historical context</h2>
        <div class="desc">Matched against the SEN1Floods11 flood-event catalogue.</div>
        {event_block}
      </div>
    </section>

    <section id="analytics">
      <div class="card">
        <h2>Analytics</h2>
        <div class="desc">Per-pixel confidence distribution.</div>
        <h3 style="margin-top:16px">Confidence histogram</h3>
        <div class="chart-wrap">
          {conf_block}
        </div>
        {band_block}
      </div>
    </section>

    <section id="briefing">
      <div class="card">
        <h2>Full briefing</h2>
        <div class="desc">Complete assessment report. Copy into incident tracking systems.</div>
        <pre class="report">{briefing}</pre>
      </div>
    </section>

    <footer>
      <div>SEN1Floods11 &middot; {model_used}</div>
      <div>Hydrographic Survey &middot; {datetime.now().strftime("%Y-%m-%d")}</div>
    </footer>
  </main>
</div>

<script>{_JS}</script>
</body>
</html>'''

    out = OUTPUT_DIR / 'reports' / f'{tile_id}_report.html'
    out.write_text(html, encoding='utf-8')
    return str(out)


def build_inline_html(tile_id, r, band_weights=None, band_names=None):
    """Same report but with map & overlay inlined as data URLs — for embedding directly in Gradio."""
    # Reuse generate_report_page and then rewrite relative paths to absolute/inline
    report_path = generate_report_page(tile_id, r, band_weights=band_weights, band_names=band_names)
    html = Path(report_path).read_text(encoding='utf-8')
    reports_dir = OUTPUT_DIR / 'reports'
    # Make asset paths absolute file:// for Gradio's HTML component, or embed overlay
    overlay_fs = OUTPUT_DIR / 'visualizations' / f'{tile_id}_overlay.png'
    if overlay_fs.exists():
        b64 = base64.b64encode(overlay_fs.read_bytes()).decode()
        html = html.replace(f'../visualizations/{tile_id}_overlay.png', f'data:image/png;base64,{b64}')
    map_fs = OUTPUT_DIR / 'maps' / f'{tile_id}_flood_map.html'
    if map_fs.exists():
        # Inline the map html as srcdoc
        map_html = map_fs.read_text(encoding='utf-8').replace('"', '&quot;')
        html = html.replace(
            f'<iframe class="map" src="../maps/{tile_id}_flood_map.html"></iframe>',
            f'<iframe class="map" srcdoc="{map_html}"></iframe>'
        )
    return html

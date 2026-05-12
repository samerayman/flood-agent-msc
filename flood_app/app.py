"""Flood Assessment — Gradio UI v3 (compact top bar + 2-column workspace).

Layout:
- Sticky top bar: logo + scene picker (input + pills + upload + Analyze + Clear), one row.
- Workspace split: chat on the left (~35%), report iframe on the right (~65%), both filling 100vh.

Run:  python C:/Users/Samer/flood_app/app.py
"""
import os, sys, json, time, shutil, uuid, html as _html
from pathlib import Path
import gradio as gr

_here = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_here)
if _parent not in sys.path:
    sys.path.insert(0, _parent)
from flood_app import core, report


# ---------------- Chat message model ----------------
TOOL_DISPLAY = {
    'run_flood_detection':   ('🧠', 'Flood segmentation'),
    'calculate_area_km2':    ('📐', 'Area calculation'),
    'get_tile_location':     ('🗺️', 'Geographic location'),
    'find_populated_places': ('🏘️', 'Populated places'),
    'estimate_severity':     ('⚖️', 'Severity scoring'),
    'get_event_context':     ('📜', 'Historical event'),
}

# Each agent has its own identity: accent colour + one-line epigraph
AGENT_IDENTITY = {
    'imagery':   {'accent': '#67E8F9', 'epigraph': 'reads pixels'},     # shallow cyan
    'geography': {'accent': '#0891B2', 'epigraph': 'resolves place'},   # primary hydro
    'historical':{'accent': '#075985', 'epigraph': 'remembers'},        # bathymetric deep
    'metrics':   {'accent': '#94A8C0', 'epigraph': 'weighs'},           # foam grey
    'narrative': {'accent': '#0D9488', 'epigraph': 'explains'},         # teal
}


def _summarize_tool(fn, result):
    r = result or {}
    if fn == 'run_flood_detection':
        fpx = r.get('flood_pixels', 0) or 0
        conf = (r.get('mean_confidence') or 0) * 100
        model_tag = r.get('model_used', '')
        suffix = f" · <span style='color:#3b82f6'>{_html.escape(model_tag.replace('AttUNetGN-', ''))}</span>" if model_tag else ''
        return f"{fpx:,} flooded pixels · {conf:.1f}% confidence{suffix}"
    if fn == 'calculate_area_km2':
        return f"<b>{r.get('area_km2', 0)} km²</b>"
    if fn == 'get_tile_location':
        return f"{r.get('region', '?')} · ({r.get('center_lat', '?')}, {r.get('center_lon', '?')})"
    if fn == 'find_populated_places':
        n = r.get('place_count', 0)
        if n == 0:
            return '<span style="color:#94a3b8">No registered settlements in bounds</span>'
        names = ', '.join(p['name'] for p in (r.get('places') or [])[:3])
        suf = '…' if n > 3 else ''
        return f"<b>{n}</b> place(s) · {names}{suf}"
    if fn == 'estimate_severity':
        return f"<b>{r.get('severity_level', '?')}</b> · {r.get('severity_score', '?')}/10"
    if fn == 'get_event_context':
        if r.get('status') == 'found':
            return f"{r.get('event', '')} <span style='color:#94a3b8'>· {r.get('date', '')}</span>"
        return '<span style="color:#94a3b8">No historical metadata</span>'
    return ''


def _render_chat(messages):
    items = []
    for m in messages:
        t = m['type']
        if t == 'user':
            items.append(f'<div class="msg user"><div class="bubble">{_html.escape(m["text"])}</div></div>')
        elif t == 'agent':
            items.append(f'<div class="msg agent"><div class="bubble">{m["html"]}</div></div>')
        elif t == 'tool':
            emoji, label = TOOL_DISPLAY.get(m['fn'], ('🔧', m['fn']))
            status = m.get('status', 'running')
            klass = 'done' if status == 'done' else 'running'
            spinner = '' if status == 'done' else '<span class="spinner"></span>'
            time_tag = f'<span class="time">{m["elapsed"]:.1f}s</span>' if 'elapsed' in m else ''
            summary = f'<div class="summary">{m["summary"]}</div>' if m.get('summary') else ''
            items.append(f'''<div class="tool {klass}">
<div class="tool-head"><span class="emoji">{emoji}</span><span class="label">{label}</span>{spinner}{time_tag}</div>
{summary}
</div>''')
        elif t == 'progress':
            pct = m.get('pct', 0)
            items.append(f'''<div class="msg agent"><div class="bubble progress-bubble">
<div class="progress-head">{m["html"]}</div>
<div class="progress-label">{_html.escape(m.get("label", ""))}</div>
<div class="progress-bar"><div class="progress-fill" style="width:{pct}%"></div></div>
<div class="progress-tick">{m.get("done", 0)} / {m.get("total", 6)} steps</div>
</div></div>''')
        elif t == 'error':
            items.append(f'<div class="msg agent"><div class="bubble error">⚠ {_html.escape(m["text"])}</div></div>')
    if not items:
        body = '<div class="chat-empty"><div class="chat-empty-icon">◉</div>Ask anything about this report — towns at risk, model confidence, historical comparisons, spectral bands, severity rationale.</div>'
    else:
        body = '\n'.join(items)
    return f'<div id="chat-stream">{body}</div><script>(function(){{var s=document.getElementById("chat-stream");if(s){{s.parentElement.scrollTop=s.parentElement.scrollHeight;}}}})();</script>'


# ---------------- Helpers ----------------
def _tile_id_from_filename(filename):
    """Derive a clean tile_id from an uploaded file's name.
    Strips common SEN1Floods11 suffixes and the .tif extension."""
    base = os.path.splitext(os.path.basename(filename))[0]
    for suf in ['_S2Hand', '_S1Hand', '_LabelHand',
                '_S2Weak', '_S1Weak',
                '_S2', '_S1', '_Label', '_mask', '_PREDICTED']:
        if base.endswith(suf):
            base = base[:-len(suf)]
            break
    return base.strip() or f'upload_{uuid.uuid4().hex[:8]}'


def save_upload(file_paths, provided_id=None):
    if not file_paths:
        return None
    if provided_id:
        tile_id = provided_id
    else:
        # Use the first file's stem
        tile_id = _tile_id_from_filename(file_paths[0])
        # Avoid clobbering an existing upload with same name
        base, n = tile_id, 1
        while (core.UPLOAD_DIR / tile_id).exists():
            tile_id = f'{base}_{n}'
            n += 1
    dest = core.UPLOAD_DIR / tile_id
    dest.mkdir(parents=True, exist_ok=True)
    for fp in file_paths:
        name = os.path.basename(fp)
        shutil.copy(fp, dest / name)
    return tile_id


def iframe_src(url):
    return (f'<iframe src="{url}" '
            f'style="width:100%;height:100%;border:0;display:block;background:#0A1929;'
            f'border-radius:14px"></iframe>')


def iframe_srcdoc(html_str):
    escaped = html_str.replace('&', '&amp;').replace('"', '&quot;')
    return (f'<iframe srcdoc="{escaped}" '
            f'style="width:100%;height:100%;border:0;display:block;background:#0A1929;'
            f'border-radius:14px"></iframe>')


def _serve_url(abs_path):
    return f'/gradio_api/file={abs_path}'


# ---------------- Analysis driver ----------------
PIPELINE_STEPS = [
    ('run_flood_detection',   'Segment flood pixels',   '🧠'),
    ('calculate_area_km2',    'Measure inundated area', '📐'),
    ('get_tile_location',     'Resolve geolocation',    '🗺️'),
    ('find_populated_places', 'Find populated places',  '🏘️'),
    ('estimate_severity',     'Score severity',         '⚖️'),
    ('get_event_context',     'Match historical event', '📜'),
]
TOOL_META = {
    'assess_tile_quality':    ('🔍', 'Image quality check'),
    'run_flood_detection':    ('🧠', 'Flood segmentation'),
    'calculate_area_km2':     ('📐', 'Area calculation'),
    'get_tile_location':      ('🗺️', 'Geographic location'),
    'find_populated_places':  ('🏘️', 'Populated places'),
    'estimate_severity':      ('⚖️', 'Severity scoring'),
    'get_event_context':      ('📜', 'Historical event'),
}


PIPELINE = [
    ('run_flood_detection',   'Flood segmentation',   '🧠'),
    ('calculate_area_km2',    'Area calculation',     '📐'),
    ('get_tile_location',     'Geographic location',  '🗺️'),
    ('find_populated_places', 'Populated places',     '🏘️'),
    ('estimate_severity',     'Severity scoring',     '⚖️'),
    ('get_event_context',     'Historical event',     '📜'),
]


def _progress_iframe(tile_id, done_count, running_idx, step_data):
    """Compact 6-step checklist shown while the analysis runs."""
    safe = _html.escape(tile_id)
    total = len(PIPELINE)
    pct = int((done_count / total) * 100)
    rows = []
    for i, (key, label, icon) in enumerate(PIPELINE):
        info = step_data.get(key, {})
        if i < done_count:
            t = info.get('elapsed', 0.0)
            summary = info.get('summary', '')
            rows.append(f'''<li class="step done">
  <span class="check">✓</span><span class="ico">{icon}</span>
  <span class="label">{label}</span><span class="t mono">{t:.2f}s</span>
</li>''')
            if summary:
                rows.append(f'<li class="summary-line">{summary}</li>')
        elif i == running_idx:
            rows.append(f'''<li class="step running">
  <span class="check"><span class="spin"></span></span><span class="ico">{icon}</span>
  <span class="label">{label}</span><span class="t mono">…</span>
</li>''')
        else:
            rows.append(f'''<li class="step pending">
  <span class="check">○</span><span class="ico">{icon}</span>
  <span class="label">{label}</span>
</li>''')
    rows_html = '\n'.join(rows)
    html = f"""<!doctype html><html><head><meta charset='utf-8'>
<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap'>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0A1929;font-family:'IBM Plex Sans',system-ui,sans-serif;height:100vh;display:flex;align-items:center;justify-content:center;padding:40px;color:#E0E8F0;
  background-image:
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='480' height='480' viewBox='0 0 480 480'><g fill='none' stroke='%230891B2' stroke-width='0.7' opacity='0.16'><circle cx='240' cy='240' r='30'/><circle cx='240' cy='240' r='60'/><circle cx='240' cy='240' r='95'/><circle cx='240' cy='240' r='135'/><circle cx='240' cy='240' r='180'/><circle cx='240' cy='240' r='225'/></g></svg>"),
    linear-gradient(rgba(106,150,200,0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(106,150,200,0.04) 1px, transparent 1px);
  background-size: 480px 480px, 40px 40px, 40px 40px;
  background-position: right -120px bottom -120px, 0 0, 0 0;
  background-repeat: no-repeat, repeat, repeat}}
.card{{background:#102841;border:1px solid #2A4A6B;border-left:3px solid #0891B2;border-radius:6px;padding:26px 30px;width:100%;max-width:540px;box-shadow:0 12px 40px -12px rgba(0,0,0,.5),0 1px 3px rgba(0,0,0,.25);position:relative}}
.sat-pulse{{position:absolute;top:18px;right:22px;display:flex;align-items:center;gap:8px;font-family:'IBM Plex Mono',monospace;font-size:10px;color:#5C7491;letter-spacing:.08em;text-transform:uppercase}}
.sat-pulse .dot{{width:7px;height:7px;border-radius:50%;background:#0891B2;position:relative}}
.sat-pulse .dot::after{{content:'';position:absolute;inset:-3px;border-radius:50%;border:1.5px solid #0891B2;animation:sat-ping 2.5s ease-out infinite}}
@keyframes sat-ping{{0%{{opacity:.7;transform:scale(.8)}}80%,100%{{opacity:0;transform:scale(2.2)}}}}
.head{{display:flex;align-items:baseline;justify-content:space-between;margin-bottom:18px;padding-bottom:12px;border-bottom:1px solid #2A4A6B}}
.title{{font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:#5C7491;font-weight:500;text-transform:uppercase;letter-spacing:.22em;margin-bottom:5px}}
.tile{{font-family:'IBM Plex Mono',ui-monospace,Menlo,monospace;font-size:16px;font-weight:600;color:#E0E8F0;letter-spacing:-.005em}}
ul.steps{{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:2px}}
.step{{display:flex;align-items:center;gap:12px;padding:8px 10px;border-radius:4px;font-size:13.5px;transition:background .2s}}
.step .check{{width:18px;height:18px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:10px;font-weight:600;flex-shrink:0}}
.step.done{{color:#E0E8F0}}
.step.done .check{{background:rgba(8,145,178,0.18);color:#67E8F9}}
.step.running{{color:#E0E8F0;background:rgba(8,145,178,0.10)}}
.step.running .check{{background:transparent}}
.step.pending{{color:#5C7491}}
.step.pending .check{{background:#1A3854;color:#475569}}
.step .ico{{font-size:14px;width:18px;text-align:center;filter:saturate(0.85)}}
.step .label{{flex:1;font-family:'IBM Plex Sans',sans-serif}}
.step .t{{font-size:11px;color:#5C7491;font-family:'IBM Plex Mono',monospace}}
.summary-line{{font-family:'IBM Plex Sans',sans-serif;font-size:12px;color:#94A8C0;padding:0 10px 6px 64px;line-height:1.55}}
.summary-line b{{color:#E0E8F0;font-weight:600}}
.mono{{font-family:'IBM Plex Mono',ui-monospace,Menlo,monospace;font-variant-numeric:tabular-nums}}
.spin{{width:10px;height:10px;border-radius:50%;border:2px solid #0891B2;border-top-color:transparent;animation:spin 0.6s linear infinite;display:inline-block}}
@keyframes spin{{to{{transform:rotate(360deg)}}}}
.bar{{height:3px;background:#1A3854;border-radius:2px;overflow:hidden;margin-top:18px}}
.fill{{height:100%;width:{pct}%;background:linear-gradient(90deg,#075985,#0891B2,#67E8F9);border-radius:2px;transition:width .3s ease-out}}
.tick{{font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:#5C7491;margin-top:8px;font-variant-numeric:tabular-nums;display:flex;justify-content:space-between;letter-spacing:.08em;text-transform:uppercase}}
</style></head><body>
<div class='card'>
  <div class='sat-pulse'><span class='dot'></span><span>LIVE SOUNDING</span></div>
  <div class='head'>
    <div>
      <div class='title'>Active Survey · Tile</div>
      <div class='tile'>{safe}</div>
    </div>
  </div>
  <ul class='steps'>{rows_html}</ul>
  <div class='bar'><div class='fill'></div></div>
  <div class='tick'><span>Deterministic Pipeline</span><span>{done_count} / {total} · {pct}%</span></div>
</div></body></html>"""
    return iframe_srcdoc(html)


def _agent_section_html(agent_key, display_name, emoji, status, tool_calls, summary):
    """Render one agent's section inside the loading iframe."""
    identity = AGENT_IDENTITY.get(agent_key, {'accent': '#3B82F6', 'epigraph': ''})
    accent = identity['accent']
    epigraph = identity['epigraph']

    tool_rows = []
    for tc in tool_calls:
        t_emoji, t_label = TOOL_META.get(tc['fn'], ('🔧', tc['fn']))
        t = tc.get('elapsed', 0.0)
        tool_rows.append(f'''<li class="step done">
  <span class="check">✓</span><span class="ico">{t_emoji}</span>
  <span class="label">{t_label}</span>
  <span class="t mono">{t:.1f}s</span>
</li>''')
        if tc.get('summary'):
            tool_rows.append(f'<li class="summary-line">{tc["summary"]}</li>')
    if status == 'running' and not tool_calls:
        tool_rows.append('<li class="step running"><span class="check"><span class="spin"></span></span><span class="label">thinking…</span></li>')
    elif status == 'running' and tool_calls:
        tool_rows.append('<li class="step running"><span class="check"><span class="spin"></span></span><span class="label">working…</span></li>')

    badge_map = {'pending': '○ pending', 'running': '◐ running', 'done': '● done', 'failed': '⚠ failed'}
    badge_class = {'pending': 'agent-pending', 'running': 'agent-running', 'done': 'agent-done', 'failed': 'agent-failed'}[status]
    badge_text = badge_map[status]

    summary_html = f'<div class="agent-summary">{_html.escape(summary)}</div>' if summary else ''
    epigraph_html = f'<span class="agent-epigraph">— {_html.escape(epigraph)}</span>' if epigraph else ''

    return f'''<div class="agent-card {status}" style="--agent-accent: {accent}">
<div class="agent-head">
  <span class="agent-emoji">{emoji}</span>
  <span class="agent-name">{display_name}{epigraph_html}</span>
  <span class="agent-badge {badge_class}">{badge_text}</span>
</div>
<ul class="steps">{"".join(tool_rows)}</ul>
{summary_html}
</div>'''


def _loading_iframe(tile_id, agent_states, overall_turn=0, max_turns=30):
    """agent_states: ordered list of dicts:
         {'key', 'display_name', 'emoji', 'status', 'tool_calls' list, 'summary'}
    """
    safe = _html.escape(tile_id)
    sections = []
    for a in agent_states:
        sections.append(_agent_section_html(
            a['key'], a['display_name'], a['emoji'],
            a['status'], a.get('tool_calls', []), a.get('summary', '')
        ))
    total_tools = sum(len(a.get('tool_calls', [])) for a in agent_states)
    done_count = sum(1 for a in agent_states if a['status'] == 'done')
    total_count = len(agent_states)

    html = f"""<!doctype html><html><head><meta charset='utf-8'>
<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap'>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0A1929;font-family:'IBM Plex Sans',system-ui,sans-serif;min-height:100vh;padding:28px 32px;color:#E0E8F0;
  background-image:
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='480' height='480' viewBox='0 0 480 480'><g fill='none' stroke='%230891B2' stroke-width='0.7' opacity='0.14'><circle cx='240' cy='240' r='30'/><circle cx='240' cy='240' r='60'/><circle cx='240' cy='240' r='95'/><circle cx='240' cy='240' r='135'/><circle cx='240' cy='240' r='180'/><circle cx='240' cy='240' r='225'/></g></svg>"),
    linear-gradient(rgba(106,150,200,0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(106,150,200,0.04) 1px, transparent 1px);
  background-size: 480px 480px, 40px 40px, 40px 40px;
  background-position: right -120px bottom -120px, 0 0, 0 0;
  background-repeat: no-repeat, repeat, repeat}}
.wrap{{max-width:620px;margin:0 auto}}
.head{{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:18px;padding-bottom:14px;border-bottom:1px solid #2A4A6B}}
.title-block .title{{font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:#5C7491;font-weight:500;text-transform:uppercase;letter-spacing:.22em;margin-bottom:5px}}
.title-block .tile{{font-family:'IBM Plex Mono',ui-monospace,Menlo,monospace;font-size:16px;font-weight:600;color:#E0E8F0;letter-spacing:-.005em}}
.multi-chip{{font-family:'IBM Plex Mono',monospace;font-size:10px;font-weight:600;color:#67E8F9;background:rgba(8,145,178,0.15);padding:5px 10px;border-radius:4px;letter-spacing:.08em;white-space:nowrap;border:1px solid rgba(8,145,178,0.35);text-transform:uppercase}}
.agent-card{{background:#102841;border:1px solid #2A4A6B;border-left:3px solid var(--agent-accent,#0891B2);border-radius:6px;padding:14px 16px;margin-bottom:10px;transition:all .25s;position:relative}}
.agent-card.pending{{opacity:.45;border-left-color:#2A4A6B}}
.agent-card.running{{border-color:var(--agent-accent,#0891B2);box-shadow:0 0 0 3px color-mix(in srgb, var(--agent-accent,#0891B2) 18%, transparent),0 4px 16px -4px color-mix(in srgb, var(--agent-accent,#0891B2) 28%, transparent)}}
.agent-card.done{{background:linear-gradient(180deg,#102841,#0E243A)}}
.agent-card.failed{{border-color:#DC2626}}
.agent-head{{display:flex;align-items:center;gap:10px;margin-bottom:6px}}
.agent-emoji{{font-size:17px;filter:saturate(0.85)}}
.agent-name{{font-family:'IBM Plex Sans',sans-serif;font-weight:600;font-size:14px;color:#E0E8F0;flex:1;letter-spacing:-.005em}}
.agent-epigraph{{font-weight:400;color:var(--agent-accent,#94A8C0);margin-left:6px;font-size:12px;font-family:'IBM Plex Mono',monospace;text-transform:lowercase;letter-spacing:.02em}}
.agent-badge{{font-family:'IBM Plex Mono',monospace;font-size:9.5px;font-weight:600;padding:3px 9px;border-radius:4px;white-space:nowrap;letter-spacing:.08em;text-transform:uppercase}}
.agent-pending{{background:#1A3854;color:#5C7491;border:1px solid #2A4A6B}}
.agent-running{{background:rgba(8,145,178,0.18);color:#67E8F9;border:1px solid rgba(8,145,178,0.35)}}
.agent-done{{background:rgba(13,148,136,0.15);color:#5EEAD4;border:1px solid rgba(13,148,136,0.32)}}
.agent-failed{{background:rgba(220,38,38,0.12);color:#FCA5A5;border:1px solid rgba(220,38,38,0.30)}}
ul.steps{{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:2px}}
.step{{display:flex;align-items:center;gap:10px;padding:6px 8px;border-radius:4px;font-size:13px;color:#94A8C0}}
.step .check{{width:16px;height:16px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:10px;font-weight:600;flex-shrink:0}}
.step.done{{color:#E0E8F0}}
.step.done .check{{background:rgba(8,145,178,0.18);color:#67E8F9}}
.step.running{{color:#E0E8F0}}
.step.running .check{{background:transparent}}
.step .ico{{font-size:13px;width:16px;text-align:center;filter:saturate(0.85)}}
.step .label{{flex:1;font-family:'IBM Plex Sans',sans-serif}}
.step .t{{font-size:11px;color:#5C7491;font-family:'IBM Plex Mono',monospace}}
.summary-line{{font-size:12px;color:#94A8C0;padding:0 6px 4px 52px;font-family:'IBM Plex Sans',sans-serif;line-height:1.5}}
.summary-line b{{color:#E0E8F0;font-weight:600}}
.mono{{font-family:'IBM Plex Mono',ui-monospace,Menlo,monospace;font-variant-numeric:tabular-nums}}
.agent-summary{{font-family:'IBM Plex Sans',sans-serif;font-size:12.5px;color:#CBD5E1;padding:10px 12px;background:#0E243A;border-radius:4px;margin-top:8px;line-height:1.55;border-left:2px solid var(--agent-accent,#0891B2)}}
.spin{{width:8px;height:8px;border-radius:50%;border:2px solid var(--agent-accent,#0891B2);border-top-color:transparent;animation:spin 0.7s linear infinite;display:inline-block}}
@keyframes spin{{to{{transform:rotate(360deg)}}}}
.foot{{font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:#5C7491;margin-top:14px;padding:10px 4px 0;border-top:1px solid #2A4A6B;font-variant-numeric:tabular-nums;display:flex;justify-content:space-between;letter-spacing:.08em;text-transform:uppercase}}
</style></head><body>
<div class='wrap'>
  <div class='head'>
    <div class='title-block'>
      <div class='title'>Hydrographic Survey · Sequence 001</div>
      <div class='tile'>{safe}</div>
    </div>
    <span class='multi-chip'>● MULTI-AGENT</span>
  </div>
  {"".join(sections)}
  <div class='foot'><span>{done_count} / {total_count} agents · {total_tools} soundings</span><span>sequential orchestration</span></div>
</div></body></html>"""
    return iframe_srcdoc(html)


def _collect_result(collected, fn, result):
    """Merge a tool's result into the accumulator dict."""
    if fn == 'assess_tile_quality':
        collected['tile_quality'] = result
    elif fn == 'run_flood_detection':
        collected['detection'] = result
        collected['mask_path'] = result.get('mask_path')
        collected['prob_path'] = result.get('prob_path')
        collected['confidence'] = round((result.get('mean_confidence') or 0) * 100, 1)
        collected['flood_fraction'] = result.get('flood_fraction')
        collected['flood_pct'] = round((result.get('flood_fraction') or 0) * 100, 2)
        collected['model_used'] = result.get('model_used', '?')
    elif fn == 'calculate_area_km2':
        collected['area_km2'] = result.get('area_km2')
    elif fn == 'get_tile_location':
        collected['region'] = result.get('region')
        collected['bbox_latlon'] = result.get('bbox_latlon') or result.get('bbox')
        collected['center_lat'] = result.get('center_lat')
        collected['center_lon'] = result.get('center_lon')
    elif fn == 'find_populated_places':
        collected['places'] = result.get('places', [])
        collected['place_count'] = result.get('place_count', 0)
        collected['nearest_places'] = result.get('nearest_places', [])
    elif fn == 'estimate_severity':
        collected['severity_score'] = result.get('severity_score')
        collected['severity_level'] = result.get('severity_level')
    elif fn == 'get_event_context':
        collected['event_info'] = result


def _short_summary(fn, result):
    """One-line summary rendered under each completed tool card."""
    r = result or {}
    if fn == 'assess_tile_quality':
        q = r.get('quality', '?')
        cloud = r.get('cloud_fraction', 0) * 100
        return f"quality <b>{q}</b> · cloud <b>{cloud:.0f}%</b>"
    if fn == 'run_flood_detection':
        fpx = r.get('flood_pixels', 0) or 0
        conf = (r.get('mean_confidence') or 0) * 100
        return f"{fpx:,} flood px · {conf:.1f}% confidence"
    if fn == 'calculate_area_km2':
        return f"<b>{r.get('area_km2', 0)} km²</b>"
    if fn == 'get_tile_location':
        return f"{r.get('region', '?')} · ({r.get('center_lat', '?')}, {r.get('center_lon', '?')})"
    if fn == 'find_populated_places':
        n = r.get('place_count', 0)
        return f"<b>{n}</b> populated place(s)" if n else "no settlements in bbox"
    if fn == 'estimate_severity':
        return f"<b>{r.get('severity_level', '?')}</b> · {r.get('severity_score', '?')}/10"
    if fn == 'get_event_context':
        if r.get('status') == 'found':
            return f"matched <b>{r.get('event', '')}</b>"
        return "no historical match"
    return ''


def run_analysis(tile_id, messages, state):
    """Deterministic 6-step pipeline. The Q&A chat uses Ollama for follow-ups."""
    collected = {'tile_id': tile_id}
    state = {**state, 'collected': collected, 'tile_id': tile_id}
    step_data = {}

    yield messages, state, _progress_iframe(tile_id, 0, 0, step_data)

    for i, (fn, label, _icon) in enumerate(PIPELINE):
        yield messages, state, _progress_iframe(tile_id, i, i, step_data)

        if fn == 'run_flood_detection':
            args = {'tile_id': tile_id}
        elif fn == 'calculate_area_km2':
            args = {'mask_path': collected.get('mask_path', '')}
        elif fn == 'get_tile_location':
            args = {'tile_id': tile_id}
        elif fn == 'find_populated_places':
            args = {'bbox': collected.get('bbox_latlon') or [0, 0, 0, 0]}
        elif fn == 'estimate_severity':
            args = {'area_km2': collected.get('area_km2', 0) or 0,
                    'place_count': collected.get('place_count', 0) or 0,
                    'mean_confidence': (collected.get('detection') or {}).get('mean_confidence', 0) or 0}
        else:
            args = {'region': collected.get('region', '')}

        t0 = time.time()
        try:
            result = core.TOOLS[fn](**args)
        except Exception as e:
            result = {'error': str(e)}
        elapsed = time.time() - t0

        _collect_result(collected, fn, result)
        step_data[fn] = {'elapsed': elapsed, 'summary': _short_summary(fn, result)}
        yield messages, state, _progress_iframe(tile_id, i + 1, None, step_data)

    # Build the satellite overlay PNG and report
    try:
        core.visualize_flood_overlay(tile_id)
    except Exception:
        pass
    try:
        report_path = report.generate_report_page(tile_id, collected, serve_url=_serve_url)
    except Exception as e:
        err = (messages or []) + [{'type': 'error', 'text': f'Report error: {e}'}]
        yield err, state, gr.update()
        return
    report_url = _serve_url(report_path) + f'?t={int(time.time())}'
    yield messages, state, iframe_src(report_url)


def _init_agent_states():
    """Build the list of agent state dicts in order. All start as 'pending'."""
    states = []
    for key in SPECIALIST_ORDER:
        if key == 'metrics':
            meta = core.METRICS_AGENT
        else:
            meta = core.SPECIALISTS[key]
        states.append({
            'key': key,
            'display_name': meta['display_name'],
            'emoji': meta['emoji'],
            'status': 'pending',
            'tool_calls': [],
            'summary': '',
        })
    return states


def _find_agent(states, key):
    for a in states:
        if a['key'] == key:
            return a
    return None


def run_analysis_multiagent(tile_id, messages, state):
    """MULTI-AGENT analysis. Orchestrates 5 specialists in sequence:
    imagery → geography → historical → metrics (Python) → narrative
    Each LLM specialist decides its own tool calls. Backfill ensures critical outputs exist.
    """
    collected = {'tile_id': tile_id}
    state = {**state, 'collected': collected, 'tile_id': tile_id}

    agent_states = _init_agent_states()
    yield messages, state, _loading_iframe(tile_id, agent_states)

    # ========== Run LLM specialists in sequence ==========
    for key in ['imagery', 'geography', 'historical']:
        agent = _find_agent(agent_states, key)
        agent['status'] = 'running'
        yield messages, state, _loading_iframe(tile_id, agent_states)

        try:
            for ev in core.run_specialist(key, tile_id, collected, max_turns=5):
                kind = ev[0]
                if kind == 'tool_call':
                    # Don't render the "thinking..." row — just wait for result
                    yield messages, state, _loading_iframe(tile_id, agent_states)
                elif kind == 'tool_result':
                    _, fn, result, exec_t = ev
                    _collect_result(collected, fn, result)
                    agent['tool_calls'].append({
                        'fn': fn, 'elapsed': exec_t,
                        'summary': _short_summary(fn, result),
                    })
                    yield messages, state, _loading_iframe(tile_id, agent_states)
                elif kind == 'final':
                    _, summary = ev
                    agent['summary'] = summary[:400]
                    break
                elif kind == 'error':
                    _, msg = ev
                    agent['summary'] = f'⚠ {msg}'
                    agent['status'] = 'failed'
                    break
        except Exception as e:
            agent['summary'] = f'⚠ {e}'
            agent['status'] = 'failed'

        if agent['status'] != 'failed':
            agent['status'] = 'done'
        yield messages, state, _loading_iframe(tile_id, agent_states)

    # ========== Backfill critical tools if a specialist skipped them ==========
    all_called = {tc['fn']: tc for a in agent_states for tc in a.get('tool_calls', [])}
    critical = [
        ('imagery', 'run_flood_detection', lambda: {'tile_id': tile_id}),
        ('geography', 'get_tile_location', lambda: {'tile_id': tile_id}),
    ]
    for owner_key, fn, mkargs in critical:
        if fn not in all_called:
            owner = _find_agent(agent_states, owner_key)
            t0 = time.time()
            try:
                res = core.TOOLS[fn](**mkargs())
            except Exception as e:
                res = {'error': str(e)}
            elapsed = time.time() - t0
            _collect_result(collected, fn, res)
            owner['tool_calls'].append({
                'fn': fn, 'elapsed': elapsed,
                'summary': f"<span style='color:#f59e0b'>(backfill)</span> {_short_summary(fn, res)}",
            })
            if owner['status'] == 'failed':
                owner['status'] = 'done'
            yield messages, state, _loading_iframe(tile_id, agent_states)

    # ========== Metrics agent (pure Python — no LLM) ==========
    metrics = _find_agent(agent_states, 'metrics')
    metrics['status'] = 'running'
    yield messages, state, _loading_iframe(tile_id, agent_states)

    if collected.get('mask_path'):
        t0 = time.time()
        area_res = core.calculate_area_km2(collected['mask_path'])
        collected['area_km2'] = area_res.get('area_km2')
        metrics['tool_calls'].append({
            'fn': 'calculate_area_km2', 'elapsed': time.time() - t0,
            'summary': _short_summary('calculate_area_km2', area_res),
        })
        yield messages, state, _loading_iframe(tile_id, agent_states)

    t0 = time.time()
    sev_res = core.estimate_severity(
        area_km2=collected.get('area_km2', 0) or 0,
        place_count=collected.get('place_count', 0) or 0,
        mean_confidence=(collected.get('detection') or {}).get('mean_confidence', 0) or 0,
    )
    _collect_result(collected, 'estimate_severity', sev_res)
    metrics['tool_calls'].append({
        'fn': 'estimate_severity', 'elapsed': time.time() - t0,
        'summary': _short_summary('estimate_severity', sev_res),
    })
    metrics['summary'] = f"Computed: {collected.get('area_km2', 0)} km² flooded · severity {sev_res.get('severity_level', '?')} ({sev_res.get('severity_score', '?')}/10)."
    metrics['status'] = 'done'
    yield messages, state, _loading_iframe(tile_id, agent_states)

    # ========== Narrative specialist (LLM, no tools) ==========
    narrative = _find_agent(agent_states, 'narrative')
    narrative['status'] = 'running'
    yield messages, state, _loading_iframe(tile_id, agent_states)

    try:
        for ev in core.run_specialist('narrative', tile_id, collected, max_turns=2):
            if ev[0] == 'final':
                narrative['summary'] = ev[1][:400]
                collected['agent_summary'] = ev[1]
                break
            elif ev[0] == 'error':
                narrative['summary'] = f'⚠ {ev[1]}'
                narrative['status'] = 'failed'
                break
    except Exception as e:
        narrative['summary'] = f'⚠ {e}'
        narrative['status'] = 'failed'

    if narrative['status'] != 'failed':
        narrative['status'] = 'done'
    yield messages, state, _loading_iframe(tile_id, agent_states)

    try:
        core.visualize_flood_overlay(tile_id)
    except Exception:
        pass
    try:
        report_path = report.generate_report_page(tile_id, collected, serve_url=_serve_url)
    except Exception as e:
        err_msgs = (messages or []) + [{'type': 'error', 'text': f'Report error: {e}'}]
        yield err_msgs, state, gr.update()
        return

    report_url = _serve_url(report_path) + f'?t={int(time.time())}'
    # Chat remains untouched — no summary injected.
    yield messages, state, iframe_src(report_url)


def run_followup(user_message, messages, state):
    tile_id = state.get('tile_id')
    collected = state.get('collected', {})
    context_hint = ''
    if collected:
        ci = {k: v for k, v in collected.items() if k not in ('detection', 'places', 'event_info', 'mask_path', 'prob_path')}
        context_hint = f"\n\nKnown context for tile {tile_id}: {json.dumps(ci, default=str)[:500]}"
    query = user_message + context_hint

    messages = messages + [
        {'type': 'user', 'text': user_message},
        {'type': 'agent', 'html': '<span style="color:#94a3b8;font-style:italic">Thinking…</span>'},
    ]
    yield messages, state, gr.update()

    tool_count = 0
    try:
        for ev in core.run_agent_streaming(query, max_turns=6):
            kind = ev[0]
            if kind == 'tool_call':
                tool_count += 1
                # Inline, terse: "Using tools (N)…"
                messages[-1] = {'type': 'agent',
                                 'html': f'<span style="color:#94a3b8;font-style:italic">Using tools ({tool_count})…</span>'}
                yield messages, state, gr.update()
            elif kind == 'tool_result':
                pass  # don't expose in chat
            elif kind == 'final':
                _, answer, _coll = ev
                answer_html = _html.escape(answer or '').replace('\n', '<br>')
                messages[-1] = {'type': 'agent', 'html': answer_html or '<i>(no answer)</i>'}
                yield messages, state, gr.update()
                return
            elif kind == 'error':
                messages[-1] = {'type': 'error', 'text': str(ev[1])}
                yield messages, state, gr.update()
                return
    except Exception as e:
        messages[-1] = {'type': 'error', 'text': str(e)}
        yield messages, state, gr.update()


# ---------------- UI ----------------
PRESET_TILES = [
    {'tile_id': 'Sri-Lanka_534068', 'region': 'Sri Lanka',    'country': 'LK', 'event': '2017 monsoon',  'bands': 'S2+S1'},
    {'tile_id': 'Mekong_774566',    'region': 'Mekong Delta', 'country': 'VN', 'event': '2018 monsoon',  'bands': 'S2+S1'},
    {'tile_id': 'Paraguay_280900',  'region': 'Paraguay',     'country': 'PY', 'event': '2018 flooding', 'bands': 'S2+S1'},
]


PLACEHOLDER_HTML = """<!doctype html>
<html><head><meta charset="utf-8">
<link rel='stylesheet' href='https://rsms.me/inter/inter.css'>
<style>
body{margin:0;background:#0E1325;font-family:'Inter',system-ui,sans-serif;color:#7B8696;display:flex;align-items:center;justify-content:center;height:100vh;padding:40px;text-align:center}
.wrap{max-width:380px}
.icon{font-size:42px;margin-bottom:16px;opacity:.5;color:#22D3EE}
h2{color:#E8ECF1;margin:0 0 8px;font-size:17px;font-weight:600;letter-spacing:-.005em;font-family:'Inter',sans-serif}
p{font-size:13px;line-height:1.6;margin:0;color:#7B8696}
</style></head>
<body><div class="wrap">
<div class="icon">◉</div>
<h2>Awaiting analysis</h2>
<p>Pick a preset tile or paste a Sentinel-2 tile ID, then press Analyze.</p>
</div></body></html>"""


CUSTOM_CSS = """
/* =============================================================
   HYDROSENSE — clean light hero/landing design
   White/off-white surface · teal-cyan accent · Inter
============================================================= */
@import url('https://rsms.me/inter/inter.css');
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ---------- DARK (default) ---------- */
:root, html[data-theme="dark"] {
  --bg:             #07091A;
  --surface:        #0E1325;
  --surface-2:      #141A30;
  --surface-3:      #1B233D;
  --border:         #1F2A45;
  --border-strong:  #2A3859;
  --text:           #E8ECF1;
  --text-2:         #B7C0CD;
  --text-soft:      #7B8696;
  --text-dim:       #4F5A6E;
  --water:          #22D3EE;          /* luminous cyan */
  --water-deep:     #06B6D4;
  --water-soft:     rgba(34,211,238,0.12);
  --water-glow:     rgba(34,211,238,0.30);
  --sev-low:        #10B981;
  --sev-mod:        #F59E0B;
  --sev-high:       #F97316;
  --sev-crit:       #EF4444;
  --shadow-sm:      0 1px 2px rgba(0,0,0,0.30);
  --shadow:         0 6px 18px -4px rgba(0,0,0,0.40), 0 1px 2px rgba(0,0,0,0.20);
  --shadow-lg:      0 24px 48px -12px rgba(0,0,0,0.55), 0 1px 2px rgba(0,0,0,0.20);
  --eyebrow-size:   10.5px;
  --eyebrow-track:  0.18em;
}

/* ---------- LIGHT ---------- */
html[data-theme="light"] {
  --bg:             #FAFAF9;
  --surface:        #FFFFFF;
  --surface-2:      #F4F4F2;
  --surface-3:      #E8E7E2;
  --border:         #E5E5E0;
  --border-strong:  #D4D4CE;
  --text:           #18181B;
  --text-2:         #3F3F46;
  --text-soft:      #71717A;
  --text-dim:       #A1A1AA;
  --water:          #0891B2;
  --water-deep:     #0E7490;
  --water-soft:     rgba(8,145,178,0.10);
  --water-glow:     rgba(8,145,178,0.20);
  --shadow-sm:      0 1px 2px rgba(15,23,42,0.04);
  --shadow:         0 4px 12px -2px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
  --shadow-lg:      0 12px 32px -8px rgba(15,23,42,0.12), 0 1px 2px rgba(15,23,42,0.04);
}

/* ===== Reset ===== */
html, body { margin: 0 !important; padding: 0 !important; min-height: 100vh; }
body { background: var(--bg) !important; font-family: 'Inter', system-ui, sans-serif !important; color: var(--text); }
footer, [class*='footer-'], [data-testid='footer'] { display: none !important; }
gradio-app, gradio-app > div, gradio-app .main, .gradio-container { padding: 0 !important; margin: 0 !important; max-width: 100% !important; background: transparent !important; }
.gradio-container { min-height: 100vh; display: flex !important; flex-direction: column !important; background: var(--bg) !important; }
.fillable, .contain, .container { max-width: 100% !important; padding: 0 !important; }
.gradio-container .block, .gradio-container [class*='wrap-svelte'] { padding: 0 !important; margin: 0 !important; min-height: 0 !important; background: transparent !important; border: 0 !important; }
.gradio-container .form, .gradio-container [data-testid='textbox'] { margin: 0 !important; padding: 0 !important; min-height: 0 !important; border: 0 !important; box-shadow: none !important; background: transparent !important; }

/* Eyebrow utility — small mono uppercase tracked-out label */
.eyebrow { font-family: 'JetBrains Mono', monospace !important; font-size: var(--eyebrow-size) !important; font-weight: 500 !important; color: var(--text-soft) !important; text-transform: uppercase !important; letter-spacing: var(--eyebrow-track) !important; }

/* ===== Header (sticky 56px) ===== */
#header { display: flex !important; align-items: center !important; justify-content: space-between !important; padding: 0 28px !important; height: 56px !important; min-height: 56px !important; background: rgba(7,9,26,0.72) !important; backdrop-filter: blur(14px) saturate(140%); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 50; flex: 0 0 auto !important; flex-wrap: nowrap !important; gap: 16px !important; box-sizing: border-box; }
html[data-theme="light"] #header { background: rgba(250,250,249,0.78) !important; }
#header > * { margin: 0 !important; flex-shrink: 1 !important; }

.h-brand { display: flex; align-items: center; gap: 10px; }
.h-brand .glyph { width: 24px; height: 24px; color: var(--water); display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; filter: drop-shadow(0 0 6px var(--water-glow)); }
.h-brand .name { font-family: 'JetBrains Mono', monospace; font-weight: 600; font-size: 14.5px; color: var(--text); letter-spacing: -0.005em; }
.h-brand .tag { font-family: 'JetBrains Mono', monospace; font-size: 10px; color: var(--text-dim); letter-spacing: 0.05em; padding-left: 10px; border-left: 1px solid var(--border); margin-left: 4px; text-transform: lowercase; }

/* Header right-side action buttons (text labels) */
.h-actions { display: inline-flex !important; align-items: center !important; gap: 4px !important; flex-wrap: nowrap !important; }
.h-actions > * { margin: 0 !important; flex-shrink: 0 !important; }
.icon-btn button, button.icon-btn { background: transparent !important; color: var(--text-soft) !important; border: 1px solid transparent !important; font-family: 'Inter', sans-serif !important; font-size: 12.5px !important; font-weight: 500 !important; padding: 0 12px !important; border-radius: 8px !important; height: 32px !important; min-width: auto !important; white-space: nowrap !important; transition: all .15s !important; display: inline-flex !important; align-items: center !important; gap: 6px !important; box-shadow: none !important; }
.icon-btn button:hover { background: var(--surface-2) !important; color: var(--text) !important; }
.icon-btn.solo button { padding: 0 !important; width: 32px !important; font-size: 14px !important; }

/* ===== Phase columns ===== */
.phase { width: 100%; display: flex; flex-direction: column; }

/* ===== Phase 1 — Landing ===== */
#landing { padding: 56px 28px 24px; max-width: 960px; margin: 0 auto; width: 100%; box-sizing: border-box; }

/* Hero */
#hero { display: flex; flex-direction: column; align-items: flex-start; padding: 0 0 36px; text-align: left; }
#hero .hero-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 500; color: var(--water); letter-spacing: 0.16em; text-transform: uppercase; margin-bottom: 22px; }
#hero h1 { font-family: 'Inter', sans-serif; font-size: 48px; font-weight: 700; letter-spacing: -0.025em; line-height: 1.06; color: var(--text); margin: 0 0 18px; max-width: 780px; }
#hero .lede { font-size: 16.5px; line-height: 1.6; color: var(--text-soft); max-width: 680px; margin: 0; }

/* Input panel card */
.input-card { background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; padding: 22px !important; box-shadow: var(--shadow-sm) !important; margin-top: 0; }
.input-card > * { margin: 0 !important; }
.field-block { margin-bottom: 22px !important; }
.field-block:last-child { margin-bottom: 0 !important; }
.field-label { display: block; font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--text-soft); text-transform: uppercase; letter-spacing: 0.16em; margin-bottom: 10px; }

/* Tile ID input */
#tile-id { width: 100% !important; }
#tile-id textarea, #tile-id input { font-family: 'JetBrains Mono', monospace !important; font-size: 13.5px !important; color: var(--text) !important; border-radius: 8px !important; border: 1px solid var(--border) !important; padding: 11px 14px !important; background: var(--bg) !important; min-height: 42px !important; height: 42px !important; line-height: 20px !important; box-shadow: none !important; caret-color: var(--water) !important; transition: border-color .15s, box-shadow .15s !important; }
#tile-id textarea::placeholder, #tile-id input::placeholder { color: var(--text-dim) !important; }
#tile-id textarea:focus, #tile-id input:focus { border-color: var(--water) !important; background: var(--surface-2) !important; outline: 0 !important; box-shadow: 0 0 0 3px var(--water-soft) !important; }

/* Preset card grid */
.preset-grid { display: grid !important; grid-template-columns: repeat(3, 1fr) !important; gap: 12px !important; padding: 0 !important; }
.preset-grid > * { margin: 0 !important; min-width: 0 !important; }

.preset-card button { width: 100% !important; height: 168px !important; padding: 0 !important; background-color: var(--surface-2) !important; border: 1px solid var(--border) !important; border-radius: 10px !important; overflow: hidden !important; cursor: pointer !important; text-align: left !important; color: #fff !important; font-family: 'Inter', sans-serif !important; font-size: 12.5px !important; line-height: 1.4 !important; white-space: pre-line !important; display: flex !important; flex-direction: column !important; justify-content: flex-end !important; background-size: cover !important; background-position: center !important; padding: 14px !important; transition: all .18s !important; box-shadow: var(--shadow-sm) !important; text-shadow: 0 1px 6px rgba(0,0,0,0.65) !important; letter-spacing: -0.005em !important; font-weight: 500 !important; position: relative !important; }
.preset-card button:hover { transform: translateY(-2px) !important; border-color: var(--water) !important; box-shadow: 0 0 0 1px var(--water), 0 8px 20px -8px var(--water-glow) !important; }

/* Uploader (drop zone styled) */
.upload-btn { width: 100% !important; }
.upload-btn button, button.upload-btn { width: 100% !important; background: var(--bg) !important; color: var(--text-soft) !important; border: 1px dashed var(--border-strong) !important; font-family: 'Inter', sans-serif !important; font-size: 13px !important; font-weight: 500 !important; padding: 0 18px !important; border-radius: 10px !important; height: 70px !important; line-height: 1.4 !important; white-space: pre-line !important; min-width: auto !important; transition: all .15s !important; }
.upload-btn button:hover { background: var(--water-soft) !important; border-color: var(--water) !important; border-style: solid !important; color: var(--water) !important; }

/* Bottom button row */
.btn-row { display: flex !important; gap: 10px !important; align-items: stretch !important; padding: 0 !important; }
.btn-row > * { margin: 0 !important; }
.btn-spacer { flex: 1 !important; }

.primary-btn button, button.primary-btn { background: linear-gradient(135deg, var(--water), var(--water-deep)) !important; color: #051018 !important; font-weight: 600 !important; font-family: 'Inter', sans-serif !important; font-size: 13.5px !important; border-radius: 8px !important; border: 0 !important; box-shadow: 0 2px 6px rgba(34,211,238,0.30), 0 0 0 1px rgba(255,255,255,0.10) inset !important; padding: 0 22px !important; transition: transform .08s, box-shadow .15s, filter .15s !important; height: 42px !important; min-width: 110px !important; white-space: nowrap !important; letter-spacing: -0.005em !important; }
.primary-btn button:hover { transform: translateY(-1px) !important; box-shadow: 0 6px 20px rgba(34,211,238,0.45), 0 0 0 1px rgba(255,255,255,0.15) inset !important; filter: brightness(1.08) !important; }
html[data-theme="light"] .primary-btn button { color: #fff !important; }

.sec-btn button, button.sec-btn { background: transparent !important; color: var(--text-soft) !important; border: 1px solid var(--border) !important; font-family: 'Inter', sans-serif !important; font-size: 13px !important; font-weight: 500 !important; border-radius: 8px !important; padding: 0 16px !important; height: 42px !important; min-width: 80px !important; white-space: nowrap !important; transition: all .15s !important; }
.sec-btn button:hover { background: var(--surface-2) !important; color: var(--text) !important; border-color: var(--border-strong) !important; }

/* Capabilities strip */
.cap-strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 28px; margin-top: 32px; padding: 0; }
.cap-strip .cap { padding: 0; }
.cap-strip .cap .num { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--text-dim); letter-spacing: 0.16em; text-transform: uppercase; margin-bottom: 6px; }
.cap-strip .cap .num b { color: var(--water); margin-right: 6px; font-weight: 600; }
.cap-strip .cap .desc { font-size: 13px; color: var(--text-2); line-height: 1.5; }

/* Footer (only on landing) */
.specs { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 36px 28px 28px; flex-wrap: wrap; font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--text-dim); border-top: 1px solid var(--border); margin-top: 36px; }
.specs .item { letter-spacing: 0.04em; }

/* Every phase fills at least the viewport-below-header — prevents empty scroll space */
.phase { width: 100%; min-height: calc(100vh - 56px); box-sizing: border-box; }
/* Hidden Gradio columns/rows must take zero layout space */
.column.hide, .row.hide, .phase.hide,
.gradio-container > .hide,
.gradio-container .block.hide { display: none !important; height: 0 !important; min-height: 0 !important; padding: 0 !important; margin: 0 !important; border: 0 !important; }
/* Boot helper (script/style injection) — never render */
#boot-styles, #boot-styles * { display: none !important; }
/* ===== Phase 2 — Pipeline timeline (centered vertically inside the viewport) ===== */
#pipeline-phase { padding: 48px 28px 48px; max-width: 760px; margin: 0 auto; width: 100%; box-sizing: border-box; display: flex; flex-direction: column; justify-content: center; }
.pl-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 28px; padding-bottom: 18px; border-bottom: 1px solid var(--border); }
.pl-head .meta .label { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--text-soft); letter-spacing: 0.16em; text-transform: uppercase; margin-bottom: 6px; }
.pl-head .meta .name { font-family: 'Inter', sans-serif; font-size: 18px; font-weight: 600; color: var(--text); letter-spacing: -0.005em; }
.pl-head .meta .tile { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: var(--text-soft); margin-top: 4px; }
.pl-head .badge { display: inline-flex; align-items: center; gap: 6px; font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 600; color: var(--water); background: var(--water-soft); border: 1px solid rgba(34,211,238,0.30); padding: 5px 10px; border-radius: 6px; letter-spacing: 0.10em; text-transform: uppercase; }

.timeline { position: relative; padding-left: 0; }
.timeline::before { content: ''; position: absolute; left: 19px; top: 18px; bottom: 18px; width: 1px; background: var(--border); }
.tl-step { display: flex; align-items: flex-start; gap: 16px; padding: 12px 0; position: relative; }
.tl-step .glyph { width: 38px; height: 38px; border-radius: 8px; background: var(--surface); border: 1px solid var(--border); display: inline-flex; align-items: center; justify-content: center; font-size: 18px; flex-shrink: 0; position: relative; z-index: 1; transition: all .25s; }
.tl-step.running .glyph { border-color: var(--water); box-shadow: 0 0 0 3px var(--water-soft), 0 0 16px var(--water-glow); }
.tl-step.done .glyph { border-color: var(--sev-low); }
.tl-step .body { flex: 1; min-width: 0; padding-top: 8px; }
.tl-step .name { font-family: 'Inter', sans-serif; font-size: 14px; font-weight: 500; color: var(--text); margin: 0; }
.tl-step .summary { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--text-soft); margin-top: 4px; line-height: 1.5; }
.tl-step.pending .name { color: var(--text-dim); }
.tl-step.pending .glyph { opacity: 0.45; }
.tl-step .status { display: inline-flex; align-items: center; gap: 8px; padding-top: 8px; flex-shrink: 0; }
.tl-step .dot-pending { width: 7px; height: 7px; border-radius: 50%; background: var(--text-dim); opacity: 0.5; }
.tl-step .dot-running { width: 9px; height: 9px; border-radius: 50%; border: 2px solid var(--water); border-top-color: transparent; animation: spin 0.7s linear infinite; }
.tl-step .check-done { color: var(--sev-low); font-size: 14px; font-weight: 600; }
.tl-step .duration { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--text-soft); }
@keyframes spin { to { transform: rotate(360deg); } }

/* ===== Phase 3 — Report (single-viewport layout; report scrolls internally) ===== */
#results { padding: 18px 28px 18px; max-width: 1600px; margin: 0 auto; width: 100%; box-sizing: border-box; height: calc(100vh - 56px); overflow: hidden; }

.workspace { display: grid !important; grid-template-columns: 1fr 380px !important; gap: 18px !important; align-items: stretch !important; height: 100% !important; min-height: 0 !important; padding: 0 !important; }
.workspace > * { margin: 0 !important; height: 100% !important; min-height: 0 !important; }

/* Report column — fixed to viewport, iframe scrolls inside */
.report-col { background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; overflow: hidden !important; box-shadow: var(--shadow) !important; padding: 0 !important; height: 100% !important; display: flex !important; flex-direction: column !important; }
.report-col > * { height: 100% !important; min-height: 0 !important; flex: 1 1 auto !important; }
.report-host, .report-host > * { height: 100% !important; min-height: 0 !important; }
.report-col iframe { width: 100% !important; height: 100% !important; display: block !important; border: 0 !important; border-radius: 0 !important; background: var(--surface) !important; }

/* Chat column — fixed-height with flex children; bottom bars never collapse */
.chat-col { background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; overflow: hidden !important; box-shadow: var(--shadow) !important; padding: 0 !important; display: flex !important; flex-direction: column !important; height: 100% !important; min-height: 0 !important; position: relative !important; }
.chat-col > * { min-height: 0 !important; flex-shrink: 0 !important; }
/* The message-list region is the only flex-grow child — it claims remaining space and scrolls */
.chat-col > .chat-wrap { flex: 1 1 0 !important; overflow-y: auto !important; }

.chat-header { padding: 14px 18px !important; border-bottom: 1px solid var(--border) !important; flex: 0 0 auto !important; background: var(--surface); }
.chat-header .eyebrow-row { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }
.chat-header .eyebrow-text { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--text-soft); letter-spacing: 0.16em; text-transform: uppercase; }
.chat-header .online-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--sev-low); box-shadow: 0 0 0 3px rgba(16,185,129,0.18); }
.chat-header .subtitle { font-family: 'Inter', sans-serif; font-size: 12.5px; color: var(--text-2); }

.chat-wrap { flex: 1 1 0 !important; min-height: 0 !important; overflow-y: auto !important; background: var(--bg) !important; padding: 16px 18px !important; scroll-behavior: smooth; }
.chat-empty { color: var(--text-soft); font-size: 13px; text-align: center; padding: 60px 20px; line-height: 1.65; font-family: 'Inter', sans-serif; }
.chat-empty-icon { font-size: 30px; margin-bottom: 10px; opacity: 0.5; }
#chat-stream { display: flex; flex-direction: column; gap: 12px; }

.msg { display: flex; gap: 10px; }
.msg.user { justify-content: flex-end; }
.msg.agent::before { content: '◉'; color: var(--water); font-size: 12px; padding-top: 12px; flex-shrink: 0; filter: drop-shadow(0 0 4px var(--water-glow)); }
.msg .bubble { max-width: 88%; padding: 10px 14px; font-size: 13px; line-height: 1.55; border-radius: 10px; font-family: 'Inter', sans-serif; }
.msg.agent .bubble { background: var(--surface); color: var(--text); border: 1px solid var(--border); }
.msg.user .bubble { background: var(--surface-2); color: var(--text); border: 1px solid var(--border); }
.msg .bubble code { background: var(--surface-3); padding: 1px 6px; border-radius: 4px; font-size: 12px; font-family: 'JetBrains Mono', monospace; color: var(--water); }
.msg .bubble.error { background: rgba(239,68,68,0.10); color: #FCA5A5; border: 1px solid rgba(239,68,68,0.40); }
html[data-theme="light"] .msg .bubble.error { background: #FEF2F2; color: #B91C1C; border-color: #FCA5A5; }

/* Tool cards in chat (during analysis) */
.tool { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 13px; }
.tool.running { border-left: 3px solid var(--water); }
.tool.done { border-left: 3px solid var(--sev-low); }
.tool-head { display: flex; align-items: center; gap: 8px; color: var(--text); font-weight: 500; }
.tool-head .emoji { font-size: 14px; }
.tool-head .label { font-weight: 600; flex: 1; font-size: 13px; letter-spacing: -0.005em; }
.tool-head .time { color: var(--text-soft); font-size: 11px; font-family: 'JetBrains Mono', monospace; }
.tool .spinner { width: 9px; height: 9px; border-radius: 50%; border: 2px solid var(--water); border-top-color: transparent; animation: spin 0.7s linear infinite; display: inline-block; }
.tool .summary { color: var(--text-2); font-size: 12.5px; margin-top: 4px; padding-left: 22px; font-family: 'JetBrains Mono', monospace; }
.tool .summary b { color: var(--text); font-weight: 600; }

/* Suggested prompt chips — real Gradio buttons styled as pill chips */
.chips-row { display: flex !important; flex-wrap: wrap !important; gap: 6px !important; padding: 8px 14px 10px !important; flex: 0 0 auto !important; min-height: 36px !important; border-top: 1px solid var(--border) !important; background: var(--surface) !important; }
.chips-row > * { margin: 0 !important; flex: 0 0 auto !important; }
.chip-prompt button, button.chip-prompt { font-family: 'Inter', sans-serif !important; font-size: 11.5px !important; font-weight: 400 !important; color: var(--text-soft) !important; background: var(--surface) !important; border: 1px solid var(--border) !important; padding: 5px 11px !important; border-radius: 999px !important; cursor: pointer !important; transition: all .15s !important; white-space: nowrap !important; min-width: auto !important; height: auto !important; line-height: 1.3 !important; box-shadow: none !important; min-height: 26px !important; }
.chip-prompt button:hover { color: var(--water) !important; border-color: var(--water) !important; background: var(--water-soft) !important; }

.chat-input-bar { padding: 10px 14px !important; border-top: 1px solid var(--border) !important; display: flex !important; gap: 8px !important; align-items: center !important; background: var(--surface) !important; flex: 0 0 auto !important; min-height: 60px !important; height: 60px !important; box-sizing: border-box !important; flex-wrap: nowrap !important; visibility: visible !important; }
.chat-input-bar > * { margin: 0 !important; flex-shrink: 0 !important; }
.chat-input-bar > #chat-input { flex: 1 1 auto !important; min-width: 0 !important; }
#chat-input { flex: 1 1 auto !important; min-width: 0 !important; }
#chat-input textarea, #chat-input input { border-radius: 8px !important; border: 1px solid var(--border) !important; font-size: 13px !important; color: var(--text) !important; padding: 9px 12px !important; background: var(--bg) !important; resize: none !important; min-height: 38px !important; height: 38px !important; line-height: 20px !important; caret-color: var(--water) !important; font-family: 'Inter', sans-serif !important; width: 100% !important; box-sizing: border-box !important; }
#chat-input textarea::placeholder, #chat-input input::placeholder { color: var(--text-dim) !important; }
#chat-input textarea:focus, #chat-input input:focus { border-color: var(--water) !important; background: var(--surface-2) !important; box-shadow: 0 0 0 3px var(--water-soft) !important; outline: 0 !important; }
.send-btn button { min-width: 64px !important; height: 38px !important; padding: 0 14px !important; font-size: 12.5px !important; }

/* Scrollbar */
*::-webkit-scrollbar { width: 8px; height: 8px; }
*::-webkit-scrollbar-track { background: transparent; }
*::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 4px; }
*::-webkit-scrollbar-thumb:hover { background: var(--text-dim); }

/* Responsive */
@media (max-width: 1024px) {
  .workspace { grid-template-columns: 1fr !important; height: auto !important; }
  .chat-col { height: 50vh; }
}
@media (max-width: 720px) {
  #landing { padding: 36px 18px 16px; }
  #hero h1 { font-size: 34px; }
  #hero .lede { font-size: 14.5px; }
  .preset-grid { grid-template-columns: 1fr !important; }
  .cap-strip { grid-template-columns: 1fr; gap: 16px; }
  #header { padding: 0 18px !important; }
  .h-brand .tag { display: none; }
  #results { padding: 16px 14px 20px; }
}

/* ======================================================================
   POLISH PASS — ambient background, refined cards, smoother interactions
====================================================================== */

/* Ambient page background — very subtle dot grid + top-right radial glow */
body::before {
  content: ''; position: fixed; inset: 0; z-index: -1; pointer-events: none;
  background-image:
    radial-gradient(circle at 88% 8%, rgba(34,211,238,0.06), transparent 38%),
    radial-gradient(circle at 12% 92%, rgba(34,211,238,0.04), transparent 42%),
    radial-gradient(circle at 50% 50%, rgba(255,255,255,0.012) 1px, transparent 1px);
  background-size: 100% 100%, 100% 100%, 24px 24px;
}
html[data-theme="light"] body::before {
  background-image:
    radial-gradient(circle at 88% 8%, rgba(8,145,178,0.05), transparent 40%),
    radial-gradient(circle at 12% 92%, rgba(8,145,178,0.03), transparent 42%),
    radial-gradient(circle at 50% 50%, rgba(15,23,42,0.020) 1px, transparent 1px);
  background-size: 100% 100%, 100% 100%, 24px 24px;
}

/* Header — subtle bottom glow line (the cyan rule beneath the border) */
#header::after {
  content: ''; position: absolute; left: 0; right: 0; bottom: -1px; height: 1px;
  background: linear-gradient(90deg, transparent, rgba(34,211,238,0.35), transparent);
  opacity: 0.5; pointer-events: none;
}

/* Hero — cleaner typography rhythm + subtle separator before the input card */
#hero { padding: 80px 0 40px; align-items: flex-start; position: relative; }
#hero .hero-eyebrow { color: var(--water); position: relative; padding-left: 16px; }
#hero .hero-eyebrow::before {
  content: ''; position: absolute; left: 0; top: 50%; width: 8px; height: 1px;
  background: var(--water); transform: translateY(-50%); opacity: 0.7;
}
#hero h1 { font-size: 52px; line-height: 1.05; letter-spacing: -0.028em; font-weight: 700; }
#hero h1 .accent {
  background: linear-gradient(135deg, var(--water) 0%, var(--water-deep) 70%, var(--water) 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
  position: relative;
}
#hero .lede { font-size: 17px; line-height: 1.6; color: var(--text-2); max-width: 660px; margin-top: 4px; }

/* Section heads — small mono separator */
.field-label { display: inline-flex !important; align-items: center; gap: 8px; }
.field-label::before {
  content: ''; display: inline-block; width: 6px; height: 1px;
  background: var(--water); opacity: 0.6;
}

/* Input card — refined surface with subtle inner highlight */
.input-card {
  background: linear-gradient(180deg, var(--surface) 0%, var(--surface) 100%) !important;
  box-shadow: var(--shadow), 0 0 0 1px rgba(255,255,255,0.025) inset !important;
  border-radius: 14px !important; padding: 24px !important;
}

/* Preset cards — refined hover, gradient overlay tuning, inner glow */
.preset-card button {
  height: 184px !important; padding: 16px !important;
  border-radius: 12px !important; border-color: var(--border) !important;
  font-size: 12.5px !important; line-height: 1.45 !important;
  text-shadow: 0 1px 8px rgba(0,0,0,0.7) !important;
  transition: transform .22s cubic-bezier(.2,.7,.2,1), box-shadow .22s, border-color .22s !important;
  position: relative !important; overflow: hidden !important;
}
.preset-card button::after {
  content: 'S2+S1 · 15CH'; position: absolute; top: 12px; right: 12px;
  font-family: 'JetBrains Mono', monospace; font-size: 9.5px; font-weight: 600;
  color: var(--water); background: rgba(7,9,26,0.55); backdrop-filter: blur(6px);
  border: 1px solid rgba(34,211,238,0.30); padding: 3px 8px; border-radius: 999px;
  letter-spacing: 0.06em; text-shadow: none; line-height: 1; pointer-events: none;
}
.preset-card.band-S2 button::after { content: 'S2 · 13CH'; color: var(--text-soft); border-color: rgba(123,134,150,0.30); }
.preset-card button:hover {
  transform: translateY(-3px) !important; border-color: var(--water) !important;
  box-shadow: 0 0 0 1px var(--water), 0 12px 28px -10px var(--water-glow), 0 4px 12px -4px rgba(0,0,0,0.5) !important;
}
.preset-card button:active { transform: translateY(-1px) scale(0.995) !important; }

/* Capabilities strip — vertical separators between cells */
.cap-strip { gap: 0 !important; padding: 0 !important; }
.cap-strip .cap { padding: 0 24px !important; border-left: 1px solid var(--border); }
.cap-strip .cap:first-child { padding-left: 0 !important; border-left: 0; }
.cap-strip .cap .num b { letter-spacing: 0.04em; }

/* Footer specs — refined mono pairing */
.specs { padding: 40px 0 32px !important; gap: 16px !important; }
.specs .item { display: inline-flex; align-items: center; gap: 8px; }
.specs .item::before {
  content: '◆'; color: var(--water); font-size: 8px; opacity: 0.7;
}
.specs .item:first-child::before { content: ''; display: none; }

/* ===== Pipeline polish ===== */
#pipeline-phase .pl-head .badge {
  box-shadow: 0 0 0 4px rgba(34,211,238,0.06), 0 0 12px rgba(34,211,238,0.18);
}
.timeline { padding: 8px 0; }
.tl-step { padding: 14px 0; transition: transform .25s; }
.tl-step.running .glyph {
  animation: glyph-pulse 2s ease-in-out infinite;
}
@keyframes glyph-pulse {
  0%, 100% { box-shadow: 0 0 0 3px var(--water-soft), 0 0 14px var(--water-glow); }
  50%      { box-shadow: 0 0 0 6px rgba(34,211,238,0.18), 0 0 24px var(--water-glow); }
}
.tl-step.done { opacity: 0.92; }
.tl-step.done .glyph { background: rgba(16,185,129,0.08) !important; }
.tl-step .name { font-size: 14.5px; font-weight: 500; }
.tl-step .summary { padding-top: 2px; opacity: 0.85; }

/* ===== Chat panel polish ===== */
.chat-header { padding: 18px 18px 14px !important; }
.chat-header .eyebrow-text { color: var(--water); letter-spacing: 0.20em; }
.chat-header .subtitle { color: var(--text-2); font-size: 13px; line-height: 1.5; }
.online-dot { animation: dot-pulse 2.4s ease-in-out infinite; }
@keyframes dot-pulse {
  0%, 100% { box-shadow: 0 0 0 3px rgba(16,185,129,0.18); }
  50%      { box-shadow: 0 0 0 6px rgba(16,185,129,0.10); }
}

.chat-empty {
  padding: 50px 24px !important; color: var(--text-soft) !important; line-height: 1.7 !important;
  font-size: 13px !important;
}
.chat-empty-icon {
  display: inline-block !important; width: 32px; height: 32px; line-height: 32px;
  border-radius: 50%; background: var(--water-soft); color: var(--water);
  margin-bottom: 14px !important; opacity: 1 !important;
  box-shadow: 0 0 0 4px rgba(34,211,238,0.06);
}

/* Message bubbles — softer, with fade-in */
.msg { animation: msg-in .25s cubic-bezier(.2,.7,.2,1); }
@keyframes msg-in {
  from { opacity: 0; transform: translateY(4px); }
  to   { opacity: 1; transform: none; }
}
.msg.agent::before {
  width: 18px; height: 18px; line-height: 18px; text-align: center;
  border-radius: 50%; background: var(--water-soft); padding: 0;
  font-size: 10px; box-shadow: 0 0 0 3px rgba(34,211,238,0.06);
  margin-top: 6px;
}

/* Chip buttons — slightly tighter pill, subtle press */
.chip-prompt button:active { transform: scale(0.98) !important; }

/* Send button — match input height + cleaner glow */
.send-btn button {
  background: linear-gradient(135deg, var(--water), var(--water-deep)) !important;
  color: #051018 !important; font-weight: 600 !important; letter-spacing: 0 !important;
  text-transform: none !important; box-shadow: 0 2px 8px rgba(34,211,238,0.25) !important;
}
html[data-theme="light"] .send-btn button { color: #fff !important; }
.send-btn button:hover { box-shadow: 0 4px 14px rgba(34,211,238,0.40) !important; transform: translateY(-1px) !important; }

/* Header buttons — better hover contrast */
.icon-btn button:hover { background: var(--surface-2) !important; color: var(--water) !important; }
.icon-btn button:active { transform: scale(0.97) !important; }

/* Primary CTA — subtle inner highlight */
.primary-btn button {
  background: linear-gradient(135deg, var(--water) 0%, var(--water-deep) 100%) !important;
  position: relative !important;
}
.primary-btn button::after {
  content: ''; position: absolute; inset: 0; border-radius: inherit;
  background: linear-gradient(180deg, rgba(255,255,255,0.16), transparent 35%);
  pointer-events: none;
}

/* Secondary button — clearer ghost */
.sec-btn button { color: var(--text-2) !important; }
.sec-btn button:hover { color: var(--text) !important; background: var(--surface-2) !important; border-color: var(--border-strong) !important; }

/* Focus rings — accessible cyan ring on tab navigation */
button:focus-visible, input:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--water) !important;
  outline-offset: 2px !important;
}

/* Smoother global transitions */
button, .preset-card button, .icon-btn button { transition: background .15s, color .15s, border-color .15s, transform .15s, box-shadow .22s !important; }
"""


PIPELINE_DISPLAY = [
    ('assess_quality',         'Imagery quality assessment',    '🛰️',  'Cloud cover + tile coverage check'),
    ('run_flood_detection',    'Flood segmentation',            '🧠',  'Attention U-Net (15 channels if S2+S1, else 13)'),
    ('calculate_area_km2',     'Area calculation',              '📐',  'Pixels → km² at 10 m/px'),
    ('get_tile_location',      'Geolocation & populated places', '🌍', 'bbox → country → OSM Overpass'),
    ('estimate_severity',      'Historical match + severity',    '📚', 'SEN1Floods11 lookup + severity score'),
    ('synthesize_briefing',    'Executive briefing',             '✍️', 'Local Qwen 2.5 7B narrative'),
]


def _timeline_html(tile_id, region, done_count, running_idx, step_data):
    """Native HTML pipeline timeline (used during Phase 2)."""
    safe_tile = _html.escape(tile_id or '')
    safe_region = _html.escape(region or 'Resolving region…')
    rows = []
    for i, (key, label, icon, default_blurb) in enumerate(PIPELINE_DISPLAY):
        info = step_data.get(key, {}) or {}
        if i < done_count:
            cls = 'done'
            t = info.get('elapsed', 0.0)
            summary = info.get('summary') or default_blurb
            status = f'<span class="check-done">✓</span><span class="duration">{t:.2f}s</span>'
            body_summary = f'<div class="summary">{summary}</div>' if summary else ''
        elif i == running_idx:
            cls = 'running'
            status = '<span class="dot-running"></span><span class="duration">running…</span>'
            body_summary = f'<div class="summary">{default_blurb}</div>'
        else:
            cls = 'pending'
            status = '<span class="dot-pending"></span><span class="duration">pending</span>'
            body_summary = ''
        rows.append(
            f'<div class="tl-step {cls}">'
            f'<div class="glyph">{icon}</div>'
            f'<div class="body"><div class="name">{label}</div>{body_summary}</div>'
            f'<div class="status">{status}</div>'
            f'</div>'
        )
    return f'''<section id="pipeline-phase">
<div class="pl-head">
  <div class="meta">
    <div class="label">Active analysis</div>
    <div class="name">{safe_region}</div>
    <div class="tile">{safe_tile}</div>
  </div>
  <span class="badge">● Pipeline</span>
</div>
<div class="timeline">{"".join(rows)}</div>
</section>'''


THEME_INIT_JS = '''<script>
(function(){
  var KEY = 'hydrosense-theme';
  function apply(t){
    document.documentElement.setAttribute('data-theme', t);
    try { localStorage.setItem(KEY, t); } catch(e) {}
  }
  var t = 'dark';
  try { t = localStorage.getItem(KEY) || 'dark'; } catch(e) {}
  apply(t);
})();
</script>'''


# Lightweight client-side helper (no iframe auto-resize — the iframe scrolls internally)
HEADER_ACTIONS_JS = '''<script></script>'''


# Per-button JS payloads (attached via gr.Button.click(js=...))
THEME_TOGGLE_JS = """() => {
  const KEY = 'hydrosense-theme';
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  const next = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  try { localStorage.setItem(KEY, next); } catch(e) {}
  // Sync the iframe (same-origin) so the report flips theme too
  const iframe = document.querySelector('.report-col iframe');
  if (iframe) {
    try { iframe.contentWindow.localStorage.setItem(KEY, next); } catch(e) {}
    try { iframe.contentDocument.documentElement.setAttribute('data-theme', next); } catch(e) {}
  }
  // Update the button glyph
  const btn = document.querySelector('#theme-toggle button');
  if (btn) btn.textContent = next === 'dark' ? '🌙' : '☀';
}"""


EXPORT_PDF_JS = """() => {
  const iframe = document.querySelector('.report-col iframe');
  if (iframe && iframe.contentWindow) {
    try { iframe.contentWindow.focus(); iframe.contentWindow.print(); }
    catch(e) { window.print(); }
  } else { window.print(); }
}"""


COPY_LINK_JS = """() => {
  const url = window.location.href;
  if (navigator.clipboard) {
    navigator.clipboard.writeText(url).catch(() => {});
  } else {
    // Fallback for older browsers
    const ta = document.createElement('textarea');
    ta.value = url; document.body.appendChild(ta);
    ta.select(); document.execCommand('copy'); document.body.removeChild(ta);
  }
  const btn = document.querySelector('#copy-link button');
  if (btn) {
    const prev = btn.textContent;
    btn.textContent = 'Copied';
    setTimeout(() => { btn.textContent = prev; }, 1200);
  }
}"""


# Inline SVG glyph for the wordmark (water droplet + radar sweep)
LOGO_GLYPH_SVG = (
    '<svg class="glyph" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3 C12 3 6 9.5 6 14 a6 6 0 0 0 12 0 c0 -4.5 -6 -11 -6 -11 z" '
    'fill="rgba(34,211,238,0.16)"/>'
    '<path d="M9 13.5 a3 3 0 0 0 3 3"/>'
    '<circle cx="17" cy="6" r="0.9" fill="currentColor" stroke="none"/>'
    '</svg>'
)


# Lucide-style inline SVG icons (16px, stroke 1.5)
def _icon(name):
    paths = {
        'sun':   '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
        'moon':  '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
        'print': '<polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/>',
        'link':  '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.72-1.71"/>',
        'reset': '<polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/>',
    }
    return (f'<svg viewBox="0 0 24 24" width="14" height="14" fill="none" '
            f'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
            f'stroke-linejoin="round">{paths[name]}</svg>')


def build_ui():
    init_chat_html = _render_chat([])
    init_iframe = iframe_srcdoc(PLACEHOLDER_HTML)
    init_timeline = _timeline_html('—', '', 0, -1, {})

    # Per-card CSS rules to inject the thumbnail backgrounds (one per preset)
    card_bg_css = []
    for p in PRESET_TILES:
        thumb_path = str(core.OUTPUT_DIR / 'thumbnails' / f'{p["tile_id"]}.jpg')
        thumb_url = _serve_url(thumb_path)
        # Dark gradient overlay so white text stays legible on satellite imagery
        card_bg_css.append(
            f"#card-{p['tile_id']} button {{"
            f" background-image: linear-gradient(180deg, rgba(7,9,26,0) 30%, rgba(7,9,26,0.85) 100%), url('{thumb_url}') !important;"
            f" }}"
        )
    extra_css = '<style>' + '\n'.join(card_bg_css) + '</style>'

    with gr.Blocks(title='HydroSense — Flood Intelligence', fill_height=False) as demo:
        state = gr.State({})
        messages_state = gr.State([])

        # Theme bootstrapper + per-card CSS + header-action JS (no DOM footprint)
        gr.HTML(THEME_INIT_JS + HEADER_ACTIONS_JS + extra_css, elem_id='boot-styles')

        # ===== Header =====
        with gr.Row(elem_id='header'):
            gr.HTML(f'''<div class="h-brand">
{LOGO_GLYPH_SVG}
<span class="name">HydroSense</span>
<span class="tag">v0.1 · local</span>
</div>''')
            with gr.Row(elem_classes='h-actions'):
                # Report-phase actions (hidden until phase 3) — text-only labels
                export_btn = gr.Button('Export PDF',
                                        elem_id='export-pdf', elem_classes='icon-btn',
                                        visible=False)
                copy_btn = gr.Button('Copy link',
                                      elem_id='copy-link', elem_classes='icon-btn',
                                      visible=False)
                new_btn = gr.Button('+ New',
                                     elem_classes='icon-btn', visible=False)
                # Theme toggle (always visible) — a moon glyph in dark mode, sun in light mode (CSS-driven)
                theme_btn = gr.Button('🌙', elem_id='theme-toggle',
                                       elem_classes=['icon-btn', 'solo'])

        # ===== Phase 1 — LANDING =====
        with gr.Column(visible=True, elem_classes='phase') as landing_col:
            with gr.Column(elem_id='landing'):
                # Hero
                gr.HTML('''<section id="hero">
<div class="hero-eyebrow">Flood Assessment · Local Pipeline</div>
<h1>Turn satellite tiles into actionable flood reports.</h1>
<p class="lede">HydroSense runs an Attention U-Net flood-segmentation model locally on Sentinel-2 imagery, then layers a local LLM agent on top so you can ask follow-up questions in plain English. No cloud, no telemetry.</p>
</section>''')

                # Input card
                with gr.Column(elem_classes='input-card'):
                    # Field 1 — tile ID
                    with gr.Column(elem_classes='field-block'):
                        gr.HTML('<label class="field-label">Sentinel-2 tile ID</label>')
                        tile_input = gr.Textbox(
                            placeholder='S2_MEK_20180815_T48PUV',
                            show_label=False, container=False,
                            elem_id='tile-id', lines=1, max_lines=1,
                        )

                    # Field 2 — preset gallery
                    with gr.Column(elem_classes='field-block'):
                        gr.HTML('<label class="field-label">Or pick a preset tile</label>')
                        with gr.Row(elem_classes='preset-grid'):
                            preset_card_btns = []
                            for p in PRESET_TILES:
                                # Two visual lines: title + mono tile id; CSS draws the band pill via ::after
                                label = f"{p['region']}\n{p['country']} · {p['event']}\n{p['tile_id']}"
                                b = gr.Button(label,
                                              elem_id=f"card-{p['tile_id']}",
                                              elem_classes=['preset-card', f"band-{p['bands'].replace('+','-')}"])
                                preset_card_btns.append((b, p['tile_id']))

                    # Field 3 — uploader
                    with gr.Column(elem_classes='field-block'):
                        gr.HTML('<label class="field-label">Upload your own GeoTIFF</label>')
                        file_in = gr.UploadButton('Drop one or more .tif / .tiff files, or click to browse',
                                                   file_count='multiple',
                                                   file_types=['.tif', '.tiff'],
                                                   elem_classes='upload-btn')

                    # Bottom row: Analyze + Clear
                    with gr.Row(elem_classes='btn-row'):
                        gr.HTML('<div class="btn-spacer"></div>')
                        clear_btn = gr.Button('Clear', elem_classes='sec-btn')
                        analyze_btn = gr.Button('Analyze', elem_classes='primary-btn')

                # Capabilities strip
                gr.HTML('''<div class="cap-strip">
<div class="cap"><div class="num"><b>01</b> SEGMENT</div><div class="desc">Attention U-Net forward pass over 13 (S2-only) or 15 (S2 + S1 SAR fusion) channels.</div></div>
<div class="cap"><div class="num"><b>02</b> LOCATE</div><div class="desc">Resolve bounding box → country → OpenStreetMap populated places → exposed population.</div></div>
<div class="cap"><div class="num"><b>03</b> EXPLAIN</div><div class="desc">A local Qwen 2.5 7B drafts the briefing; the chat agent answers follow-ups using tool calls.</div></div>
</div>''')

                # Footer (only on landing)
                gr.HTML('''<div class="specs">
<span class="item">Attention U-Net · 31M params · SEN1Floods11</span>
<span class="item">Local-only · No telemetry · No cloud APIs</span>
</div>''')

        # ===== Phase 2 — PIPELINE =====
        with gr.Column(visible=False, elem_classes='phase') as pipeline_col:
            timeline_html = gr.HTML(value=init_timeline)

        # ===== Phase 3 — RESULTS =====
        with gr.Column(visible=False, elem_id='results', elem_classes='phase') as results_col:
            with gr.Row(elem_classes='workspace'):
                with gr.Column(elem_classes='report-col'):
                    report_html = gr.HTML(value=init_iframe, elem_classes='report-host')
                with gr.Column(elem_classes='chat-col'):
                    gr.HTML('''<div class="chat-header">
<div class="eyebrow-row"><span class="online-dot"></span><span class="eyebrow-text">Assistant · online</span></div>
<div class="subtitle">Ask follow-up questions about this report.</div>
</div>''')
                    chat_html = gr.HTML(value=init_chat_html, elem_classes='chat-wrap')
                    SUGGESTED = [
                        'Which towns are most at risk?',
                        'How confident is the model?',
                        'Compare to past floods',
                        'Which spectral bands mattered?',
                    ]
                    chip_btns = []
                    with gr.Row(elem_classes='chips-row'):
                        for prompt in SUGGESTED:
                            cb = gr.Button(prompt, elem_classes='chip-prompt')
                            chip_btns.append((cb, prompt))
                    with gr.Row(elem_classes='chat-input-bar'):
                        chat_input = gr.Textbox(placeholder='Ask a follow-up…',
                                                 show_label=False, container=False, lines=1,
                                                 elem_id='chat-input')
                        send_btn = gr.Button('Send', elem_classes='primary-btn send-btn')

        # ========= Handlers =========
        def _wrap(messages):
            return _render_chat(messages)

        def _start_analysis(tile_id, messages, state):
            """Generator: landing → pipeline timeline → final report."""
            tid = (tile_id or '').strip()
            if not tid:
                # Stay on landing — no surface to put error in yet, so silently ignore
                yield (messages or [], state, _wrap(messages or []), gr.update(), gr.update(),
                       gr.update(), gr.update(), gr.update(),
                       gr.update(), gr.update(), gr.update())
                return

            # Try to derive a region label from tile_id (or leave blank)
            region_guess = tid.split('_')[0].replace('-', ' ')

            # Flip layout: landing → pipeline; show header report-actions
            yield (messages or [], state, _wrap(messages or []),
                   gr.update(),                                          # report_html (no change)
                   _timeline_html(tid, region_guess, 0, 0, {}),          # timeline
                   gr.update(visible=False),                             # landing_col
                   gr.update(visible=True),                              # pipeline_col
                   gr.update(visible=False),                             # results_col
                   gr.update(visible=True),                              # export_btn
                   gr.update(visible=True),                              # copy_btn
                   gr.update(visible=True))                              # new_btn

            # Stream analysis. We re-derive timeline state from the tool steps that completed.
            collected = {'tile_id': tid}
            local_state = {**state, 'collected': collected, 'tile_id': tid}
            step_data = {}
            done_count = 0
            running = 0

            # Push the initial timeline (step 0 running)
            yield (messages or [], local_state, _wrap(messages or []),
                   gr.update(),
                   _timeline_html(tid, region_guess, done_count, running, step_data),
                   gr.update(), gr.update(), gr.update(),
                   gr.update(), gr.update(), gr.update())

            # Run the 6 fast pipeline steps inline (matching PIPELINE_STEPS / PIPELINE)
            FAST = [
                ('run_flood_detection',   lambda: {'tile_id': tid}),
                ('calculate_area_km2',    lambda: {'mask_path': collected.get('mask_path', '')}),
                ('get_tile_location',     lambda: {'tile_id': tid}),
                ('find_populated_places', lambda: {'bbox': collected.get('bbox_latlon') or [0,0,0,0]}),
                ('estimate_severity',     lambda: {'area_km2': collected.get('area_km2', 0) or 0,
                                                    'place_count': collected.get('place_count', 0) or 0,
                                                    'mean_confidence': (collected.get('detection') or {}).get('mean_confidence', 0) or 0}),
                ('get_event_context',     lambda: {'region': collected.get('region', '')}),
            ]

            # Map fast tool index → display key (the timeline shows 6 categories)
            DISP_KEYS = ['assess_quality','run_flood_detection','calculate_area_km2',
                         'get_tile_location','estimate_severity','synthesize_briefing']

            # Phase 0 = quality assess (no actual call — just a synthetic step that completes immediately)
            t0 = time.time()
            try:
                qres = core.TOOLS['assess_tile_quality'](tile_id=tid)
                qual = qres.get('quality', '?'); cloud = (qres.get('cloud_fraction', 0) or 0) * 100
                step_data['assess_quality'] = {'elapsed': time.time() - t0,
                                                'summary': f"quality {qual} · cloud {cloud:.0f}%"}
            except Exception as e:
                step_data['assess_quality'] = {'elapsed': time.time() - t0, 'summary': f'(skipped: {e})'}
            done_count = 1; running = 1
            yield (messages or [], local_state, _wrap(messages or []),
                   gr.update(),
                   _timeline_html(tid, region_guess, done_count, running, step_data),
                   gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())

            # Steps 1..5: the actual pipeline tools, with timeline updates
            for idx, (fn, mkargs) in enumerate(FAST):
                t0 = time.time()
                try:
                    result = core.TOOLS[fn](**mkargs())
                except Exception as e:
                    result = {'error': str(e)}
                elapsed = time.time() - t0
                _collect_result(collected, fn, result)

                # Map this fast step → display key for the timeline
                disp_idx = {
                    'run_flood_detection': 1,
                    'calculate_area_km2':  2,
                    'get_tile_location':   3,
                    'find_populated_places': 3,    # rolled into the same display step
                    'estimate_severity':   4,
                    'get_event_context':   4,      # rolled into the same display step
                }[fn]
                disp_key = DISP_KEYS[disp_idx]
                # Accumulate summary for combined display steps
                prev = step_data.get(disp_key, {}) or {}
                prev_summary = prev.get('summary', '')
                new_summary = _short_summary(fn, result)
                merged = (prev_summary + ' · ' + new_summary).strip(' ·') if prev_summary else new_summary
                step_data[disp_key] = {'elapsed': prev.get('elapsed', 0) + elapsed, 'summary': merged}
                # Compute done_count = highest completed disp_idx + 1 (capped at 5; step 5 is briefing)
                done_count = max(done_count, disp_idx + 1)
                running = min(done_count, 5)
                yield (messages or [], local_state, _wrap(messages or []),
                       gr.update(),
                       _timeline_html(tid, collected.get('region') or region_guess, done_count, running, step_data),
                       gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())

            # Step 5 — synthesize briefing (Python local function)
            t0 = time.time()
            briefing = ''
            try:
                briefing = core.synthesize_briefing(tid, collected)
                collected['agent_summary'] = briefing
            except Exception as e:
                briefing = f'(briefing skipped: {e})'
            step_data['synthesize_briefing'] = {'elapsed': time.time() - t0,
                                                 'summary': f"{len(briefing)} chars · local LLM"}
            done_count = 6; running = -1
            yield (messages or [], local_state, _wrap(messages or []),
                   gr.update(),
                   _timeline_html(tid, collected.get('region') or region_guess, done_count, running, step_data),
                   gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())

            # Build the satellite-overlay PNG + the report HTML
            try:
                core.visualize_flood_overlay(tid)
            except Exception:
                pass
            try:
                report_path = report.generate_report_page(tid, collected, serve_url=_serve_url)
                report_url = _serve_url(report_path) + f'?t={int(time.time())}'
                report_iframe = iframe_src(report_url)
            except Exception as e:
                report_iframe = iframe_srcdoc(f'<html><body style="background:#0E1325;color:#FCA5A5;font-family:Inter,sans-serif;padding:30px">Report error: {_html.escape(str(e))}</body></html>')

            # Final yield — flip to results phase, hide pipeline phase
            yield (messages or [], local_state, _wrap(messages or []),
                   report_iframe,
                   gr.update(),
                   gr.update(visible=False),                              # landing
                   gr.update(visible=False),                              # pipeline
                   gr.update(visible=True),                               # results
                   gr.update(), gr.update(), gr.update())

        def on_analyze(tile_id, messages, state):
            yield from _start_analysis(tile_id, messages, state)

        def on_upload(files, messages, state):
            if not files:
                yield (messages or [], state, _wrap(messages or []),
                       gr.update(), gr.update(),
                       gr.update(), gr.update(), gr.update(),
                       gr.update(), gr.update(), gr.update())
                return
            paths = [f.name if hasattr(f, 'name') else f for f in files]
            tid = save_upload(paths)
            if tid is None:
                yield (messages or [], state, _wrap(messages or []),
                       gr.update(), gr.update(),
                       gr.update(), gr.update(), gr.update(),
                       gr.update(), gr.update(), gr.update())
                return
            yield from _start_analysis(tid, messages, state)

        def on_send(msg, messages, state):
            if not (msg or '').strip():
                yield messages or [], state, _wrap(messages or []), '', gr.update()
                return
            for m, s, r in run_followup(msg.strip(), messages or [], state):
                yield m, s, _wrap(m), '', r

        def on_new():
            return ([], {}, _render_chat([]), iframe_srcdoc(PLACEHOLDER_HTML), '',
                    init_timeline,
                    gr.update(visible=True),    # landing
                    gr.update(visible=False),   # pipeline
                    gr.update(visible=False),   # results
                    gr.update(visible=False),   # export
                    gr.update(visible=False),   # copy
                    gr.update(visible=False))   # new

        def on_clear():
            return [], {}, _render_chat([]), ''

        # Outputs for analyze flows (11 elements):
        analyze_outputs = [messages_state, state, chat_html, report_html, timeline_html,
                            landing_col, pipeline_col, results_col,
                            export_btn, copy_btn, new_btn]

        def _make_preset_handler(target_tile):
            def _handler(_ignored, m, s):
                yield from _start_analysis(target_tile, m, s)
            return _handler

        for b, tid in preset_card_btns:
            b.click(_make_preset_handler(tid),
                    inputs=[b, messages_state, state],
                    outputs=analyze_outputs)

        analyze_btn.click(on_analyze,
                           inputs=[tile_input, messages_state, state],
                           outputs=analyze_outputs)
        tile_input.submit(on_analyze,
                           inputs=[tile_input, messages_state, state],
                           outputs=analyze_outputs)
        file_in.upload(on_upload,
                        inputs=[file_in, messages_state, state],
                        outputs=analyze_outputs)

        send_btn.click(on_send, inputs=[chat_input, messages_state, state],
                        outputs=[messages_state, state, chat_html, chat_input, report_html])
        chat_input.submit(on_send, inputs=[chat_input, messages_state, state],
                           outputs=[messages_state, state, chat_html, chat_input, report_html])

        # Suggested-prompt chips → run the agent directly with that prompt
        def _make_chip_handler(prompt_text):
            def _handler(messages, st):
                for m, s, r in run_followup(prompt_text, messages or [], st):
                    yield m, s, _wrap(m), r
            return _handler

        for cb, prompt_text in chip_btns:
            cb.click(_make_chip_handler(prompt_text),
                     inputs=[messages_state, state],
                     outputs=[messages_state, state, chat_html, report_html])

        clear_btn.click(on_clear,
                         outputs=[messages_state, state, chat_html, tile_input])

        new_btn.click(on_new,
                       outputs=[messages_state, state, chat_html, report_html, tile_input,
                                timeline_html,
                                landing_col, pipeline_col, results_col,
                                export_btn, copy_btn, new_btn])

        # Header buttons — pure client-side actions wired via JS
        theme_btn.click(fn=None, inputs=None, outputs=None, js=THEME_TOGGLE_JS)
        export_btn.click(fn=None, inputs=None, outputs=None, js=EXPORT_PDF_JS)
        copy_btn.click(fn=None, inputs=None, outputs=None, js=COPY_LINK_JS)

    return demo


if __name__ == '__main__':
    demo = build_ui()
    demo.queue(default_concurrency_limit=4).launch(
        server_name='127.0.0.1', server_port=7860,
        share=False, show_error=True, inbrowser=True,
        css=CUSTOM_CSS,
        allowed_paths=[str(core.OUTPUT_DIR)],
        theme=gr.themes.Soft(primary_hue='cyan', neutral_hue='slate',
                              font=[gr.themes.GoogleFont('Inter'), 'system-ui']),
    )

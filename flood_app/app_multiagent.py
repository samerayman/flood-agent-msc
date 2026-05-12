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


def _summarize_tool(fn, result):
    r = result or {}
    if fn == 'run_flood_detection':
        fpx = r.get('flood_pixels', 0) or 0
        conf = (r.get('mean_confidence') or 0) * 100
        return f"{fpx:,} flooded pixels · {conf:.1f}% confidence"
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
        body = '<div class="chat-empty"><div class="chat-empty-icon">💬</div>Pick a scene above and press <b>Analyze</b>, or ask a question once a report is loaded.</div>'
    else:
        body = '\n'.join(items)
    return f'<div id="chat-stream">{body}</div><script>(function(){{var s=document.getElementById("chat-stream");if(s){{s.parentElement.scrollTop=s.parentElement.scrollHeight;}}}})();</script>'


# ---------------- Helpers ----------------
def save_upload(file_paths, provided_id=None):
    if not file_paths:
        return None
    tile_id = provided_id or f'upload_{uuid.uuid4().hex[:8]}'
    dest = core.UPLOAD_DIR / tile_id
    dest.mkdir(parents=True, exist_ok=True)
    for fp in file_paths:
        name = os.path.basename(fp)
        shutil.copy(fp, dest / name)
    return tile_id


def iframe_src(url):
    return (f'<iframe src="{url}" '
            f'style="width:100%;height:100%;border:0;display:block;background:#f8fafc;'
            f'border-radius:14px"></iframe>')


def iframe_srcdoc(html_str):
    escaped = html_str.replace('&', '&amp;').replace('"', '&quot;')
    return (f'<iframe srcdoc="{escaped}" '
            f'style="width:100%;height:100%;border:0;display:block;background:#f8fafc;'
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


# Fixed order in which specialists run
SPECIALIST_ORDER = ['imagery', 'geography', 'historical', 'metrics', 'narrative']


def _agent_section_html(agent_key, display_name, emoji, status, tool_calls, summary):
    """Render one agent's section inside the loading iframe."""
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

    badge_map = {'pending': '⚪ pending', 'running': '⏳ running', 'done': '✓ done', 'failed': '⚠ failed'}
    badge_class = {'pending': 'agent-pending', 'running': 'agent-running', 'done': 'agent-done', 'failed': 'agent-failed'}[status]
    badge_text = badge_map[status]

    summary_html = f'<div class="agent-summary">{_html.escape(summary)}</div>' if summary else ''

    return f'''<div class="agent-card {status}">
<div class="agent-head">
  <span class="agent-emoji">{emoji}</span>
  <span class="agent-name">{display_name}</span>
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

    html = f"""<!doctype html><html><head><meta charset='utf-8'><style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f8fafc;font-family:'Inter',system-ui,sans-serif;min-height:100vh;padding:28px 32px;color:#0f172a}}
.wrap{{max-width:620px;margin:0 auto}}
.head{{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px}}
.title-block .title{{font-size:11px;color:#64748b;font-weight:700;text-transform:uppercase;letter-spacing:.1em;margin-bottom:4px}}
.title-block .tile{{font-family:ui-monospace,Menlo,monospace;font-size:17px;font-weight:700;color:#0f172a;letter-spacing:-.01em}}
.multi-chip{{font-size:10.5px;font-weight:700;color:#6d28d9;background:#ede9fe;padding:4px 10px;border-radius:999px;letter-spacing:.04em;white-space:nowrap}}
.agent-card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 14px;margin-bottom:8px;transition:all .2s}}
.agent-card.pending{{opacity:.5}}
.agent-card.running{{border-color:#3b82f6;box-shadow:0 0 0 3px rgba(59,130,246,.1)}}
.agent-card.done{{border-color:#d1fae5;background:#f0fdf4}}
.agent-card.failed{{border-color:#fca5a5;background:#fef2f2}}
.agent-head{{display:flex;align-items:center;gap:10px;margin-bottom:6px}}
.agent-emoji{{font-size:18px}}
.agent-name{{font-weight:600;font-size:13.5px;flex:1}}
.agent-badge{{font-size:10px;font-weight:600;padding:3px 8px;border-radius:999px;white-space:nowrap}}
.agent-pending{{background:#f1f5f9;color:#94a3b8}}
.agent-running{{background:#dbeafe;color:#1d4ed8}}
.agent-done{{background:#dcfce7;color:#16a34a}}
.agent-failed{{background:#fee2e2;color:#991b1b}}
ul.steps{{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:2px}}
.step{{display:flex;align-items:center;gap:10px;padding:6px 8px;border-radius:6px;font-size:13px}}
.step .check{{width:16px;height:16px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:10px;font-weight:700;flex-shrink:0}}
.step.done .check{{background:#dcfce7;color:#16a34a}}
.step.running{{color:#1d4ed8}}
.step.running .check{{background:transparent}}
.step .ico{{font-size:13px;width:16px;text-align:center}}
.step .label{{flex:1}}
.step .t{{font-size:11px;color:#94a3b8}}
.summary-line{{font-size:11.5px;color:#475569;padding:0 6px 4px 52px;font-style:italic}}
.mono{{font-family:ui-monospace,Menlo,monospace;font-variant-numeric:tabular-nums}}
.agent-summary{{font-size:12px;color:#475569;padding:8px 10px;background:#f8fafc;border-radius:8px;margin-top:6px;line-height:1.5;border-left:3px solid #3b82f6}}
.spin{{width:8px;height:8px;border-radius:50%;border:2px solid #3b82f6;border-top-color:transparent;animation:spin 0.7s linear infinite;display:inline-block}}
@keyframes spin{{to{{transform:rotate(360deg)}}}}
.foot{{font-size:11px;color:#94a3b8;margin-top:12px;font-variant-numeric:tabular-nums;display:flex;justify-content:space-between;padding:0 2px}}
</style></head><body>
<div class='wrap'>
  <div class='head'>
    <div class='title-block'>
      <div class='title'>Analyzing tile</div>
      <div class='tile'>{safe}</div>
    </div>
    <span class='multi-chip'>🤖 MULTI-AGENT</span>
  </div>
  {"".join(sections)}
  <div class='foot'><span>{done_count} / {total_count} agents done · {total_tools} tool calls</span><span>sequential orchestration</span></div>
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


def run_analysis(tile_id, messages, state):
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
PLACEHOLDER_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><style>
body{margin:0;background:#f8fafc;font-family:'Inter',system-ui,sans-serif;color:#64748b;display:flex;align-items:center;justify-content:center;height:100vh;padding:40px;text-align:center}
.wrap{max-width:420px}
.icon{font-size:72px;margin-bottom:18px;filter:drop-shadow(0 8px 16px rgba(59,130,246,0.25))}
h2{color:#0f172a;margin:0 0 10px;font-size:24px;font-weight:700;letter-spacing:-.02em}
p{font-size:14px;line-height:1.6;margin:0 0 16px}
.hint{display:inline-flex;gap:8px;align-items:center;font-size:12px;color:#94a3b8;background:#fff;padding:6px 12px;border-radius:999px;border:1px solid #e2e8f0}
</style></head>
<body>
<div class="wrap">
<div class="icon">🌊</div>
<h2>Flood Assessment Report</h2>
<p>Pick a tile at the top of the page and press <b>Analyze</b>. The interactive report will render here.</p>
<div class="hint">· 6 tools · ~4s on CPU ·</div>
</div></body></html>"""


CUSTOM_CSS = """
/* ======== Global reset ======== */
html, body { height: 100vh !important; margin: 0 !important; padding: 0 !important; overflow: hidden !important; }
body { background: #eef2f6 !important; font-family: 'Inter', system-ui, sans-serif !important; }
footer, [class*='footer-'], [data-testid='footer'] { display: none !important; }
gradio-app, gradio-app > div, gradio-app .main, .gradio-container { padding: 0 !important; margin: 0 !important; max-width: 100% !important; background: transparent !important; }
.gradio-container { height: 100vh !important; display: flex !important; flex-direction: column !important; overflow: hidden !important; }
.fillable, .contain, .container { max-width: 100% !important; padding: 0 !important; }

/* Kill Gradio's per-block padding/margin/min-height that wrecks flex layouts */
.gradio-container .block, .gradio-container [class*='wrap-svelte'] { padding: 0 !important; margin: 0 !important; min-height: 0 !important; background: transparent !important; border: 0 !important; }
.gradio-container .form, .gradio-container [data-testid='textbox'] { margin: 0 !important; padding: 0 !important; min-height: 0 !important; border: 0 !important; box-shadow: none !important; background: transparent !important; }

/* ======== Top bar ======== */
#topbar { display: flex !important; flex-wrap: nowrap !important; align-items: center !important; gap: 8px !important; padding: 10px 16px !important; background: rgba(255,255,255,0.96) !important; backdrop-filter: blur(12px); border-bottom: 1px solid #e2e8f0; flex: 0 0 auto !important; height: 58px; box-sizing: border-box; overflow: hidden; }
#topbar > * { margin: 0 !important; flex-shrink: 0 !important; }
#topbar .brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 14px; color: #0f172a; letter-spacing: -0.01em; white-space: nowrap; padding-right: 6px; }
#topbar .brand .logo { font-size: 22px; filter: drop-shadow(0 2px 4px rgba(59,130,246,0.25)); }
#topbar .brand .chip { font-size: 10.5px; font-weight: 500; color: #64748b; padding: 3px 9px; border-radius: 999px; background: #f1f5f9; border: 1px solid #e2e8f0; }

/* Tile input in topbar — flex-grow to take remaining space */
#tile-id { flex: 1 1 280px !important; max-width: 340px; }
#tile-id textarea, #tile-id input { font-family: ui-monospace, 'SF Mono', Menlo, monospace !important; font-size: 13px !important; color: #0f172a !important; border-radius: 10px !important; border: 1px solid #e2e8f0 !important; padding: 8px 12px !important; background: #f8fafc !important; min-height: 36px !important; height: 36px !important; line-height: 20px !important; box-shadow: none !important; caret-color: #3b82f6 !important; }
#tile-id textarea::placeholder, #tile-id input::placeholder { color: #94a3b8 !important; opacity: 1 !important; }
#tile-id textarea:focus, #tile-id input:focus { border-color: #3b82f6 !important; background: #fff !important; outline: 0 !important; box-shadow: 0 0 0 3px rgba(59,130,246,0.12) !important; }

/* Pills */
.pill button, button.pill { background: #f8fafc !important; color: #475569 !important; border: 1px solid #e2e8f0 !important; font-size: 11.5px !important; font-weight: 500 !important; padding: 0 10px !important; border-radius: 8px !important; box-shadow: none !important; height: 36px !important; line-height: 1 !important; white-space: nowrap !important; min-width: auto !important; }
.pill button:hover { background: #eff6ff !important; border-color: #93c5fd !important; color: #1d4ed8 !important; }

/* Upload button — compact */
.upload-btn button, button.upload-btn { background: #f8fafc !important; color: #475569 !important; border: 1px dashed #cbd5e1 !important; font-size: 12px !important; font-weight: 500 !important; padding: 0 12px !important; border-radius: 10px !important; height: 36px !important; line-height: 1 !important; white-space: nowrap !important; min-width: auto !important; }
.upload-btn button:hover { background: #eff6ff !important; border-color: #3b82f6 !important; color: #1d4ed8 !important; }

/* Primary / secondary buttons */
.primary-btn button, button.primary-btn { background: linear-gradient(180deg, #1e293b, #0f172a) !important; color: #fff !important; font-weight: 600 !important; font-size: 13px !important; border-radius: 10px !important; border: 0 !important; box-shadow: 0 1px 2px rgba(15,23,42,.1), 0 0 0 1px rgba(255,255,255,0.08) inset !important; padding: 0 16px !important; transition: transform .08s, box-shadow .12s !important; height: 36px !important; min-width: 84px !important; white-space: nowrap !important; }
.primary-btn button:hover { transform: translateY(-1px) !important; box-shadow: 0 4px 12px rgba(15,23,42,.18), 0 0 0 1px rgba(255,255,255,0.08) inset !important; }
.sec-btn button, button.sec-btn { background: #fff !important; color: #475569 !important; border: 1px solid #e2e8f0 !important; font-size: 12px !important; border-radius: 10px !important; padding: 0 12px !important; height: 36px !important; min-width: 60px !important; white-space: nowrap !important; }
.sec-btn button:hover { background: #f8fafc !important; color: #0f172a !important; }

/* ======== Workspace — flexbox, full-height row ======== */
#workspace { flex: 1 1 auto !important; display: flex !important; flex-direction: row !important; gap: 12px !important; padding: 12px !important; min-height: 0 !important; overflow: hidden !important; }
#workspace > * { min-height: 0 !important; height: 100% !important; }

/* Chat column — fixed width, full height */
.chat-col { flex: 0 0 380px !important; display: flex !important; flex-direction: column !important; background: #fff !important; border: 1px solid #e2e8f0 !important; border-radius: 14px !important; overflow: hidden !important; box-shadow: 0 1px 3px rgba(15,23,42,0.04) !important; padding: 0 !important; height: 100% !important; }
.chat-col > * { min-height: 0; }

.chat-header { padding: 14px 16px 10px !important; border-bottom: 1px solid #f1f5f9 !important; flex: 0 0 auto !important; }
.chat-header .title { font-size: 13px; font-weight: 600; color: #0f172a; }
.chat-header .subtitle { font-size: 11.5px; color: #94a3b8; margin-top: 2px; }

/* Chat stream: the one that grows and scrolls */
.chat-wrap { flex: 1 1 auto !important; min-height: 0 !important; overflow-y: auto !important; background: #f8fafc !important; padding: 14px !important; scroll-behavior: smooth; }
.chat-empty { color: #94a3b8; font-size: 13px; text-align: center; padding: 40px 20px; font-style: italic; line-height: 1.6; }
.chat-empty-icon { font-size: 32px; margin-bottom: 10px; font-style: normal; }
#chat-stream { display: flex; flex-direction: column; gap: 10px; }

.msg { display: flex; }
.msg.user { justify-content: flex-end; }
.msg .bubble { max-width: 88%; padding: 10px 14px; font-size: 13.5px; line-height: 1.55; border-radius: 14px; }
.msg.agent .bubble { background: #fff; color: #0f172a; border: 1px solid #e2e8f0; border-top-left-radius: 4px; }
.msg.user .bubble { background: #0f172a; color: #fff; border-top-right-radius: 4px; }
.msg .bubble code { background: rgba(15,23,42,0.06); padding: 1px 6px; border-radius: 4px; font-size: 12px; }
.msg.user .bubble code { background: rgba(255,255,255,0.15); color: #fff; }
.msg .bubble.error { background: #fee2e2; color: #991b1b; border-color: #fecaca; }
.msg .bubble.progress-bubble { background: #fff; border: 1px solid #e2e8f0; padding: 12px 14px; min-width: 240px; }
.progress-head { font-size: 13px; color: #0f172a; margin-bottom: 2px; }
.progress-label { font-size: 12px; color: #64748b; font-style: italic; margin-bottom: 8px; }
.progress-bar { height: 4px; background: #f1f5f9; border-radius: 2px; overflow: hidden; }
.progress-fill { height: 100%; background: linear-gradient(90deg, #3b82f6, #60a5fa); border-radius: 2px; transition: width 0.3s cubic-bezier(.2,.8,.2,1); }
.progress-tick { font-size: 10.5px; color: #94a3b8; margin-top: 4px; font-variant-numeric: tabular-nums; }

.tool { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 10px 14px; font-size: 13px; box-shadow: 0 1px 2px rgba(15,23,42,0.03); }
.tool.running { border-left: 3px solid #f59e0b; }
.tool.done { border-left: 3px solid #10b981; }
.tool-head { display: flex; align-items: center; gap: 8px; color: #0f172a; font-weight: 500; }
.tool-head .emoji { font-size: 15px; }
.tool-head .label { font-weight: 600; flex: 1; }
.tool-head .time { color: #94a3b8; font-size: 11px; font-weight: 400; }
.tool .spinner { width: 10px; height: 10px; border-radius: 50%; border: 2px solid #f59e0b; border-top-color: transparent; animation: spin 0.6s linear infinite; display: inline-block; }
@keyframes spin { to { transform: rotate(360deg); } }
.tool .summary { color: #475569; font-size: 12.5px; margin-top: 4px; padding-left: 24px; }
.tool .summary b { color: #0f172a; font-weight: 600; }

/* Chat input at bottom of chat column */
.chat-input-bar { padding: 10px 12px !important; border-top: 1px solid #f1f5f9 !important; display: flex !important; gap: 8px !important; align-items: center !important; background: #fff !important; flex: 0 0 auto !important; }
.chat-input-bar > * { margin: 0 !important; }
#chat-input { flex: 1 !important; }
#chat-input textarea { border-radius: 10px !important; border: 1px solid #e2e8f0 !important; font-size: 13px !important; color: #0f172a !important; padding: 8px 12px !important; background: #f8fafc !important; resize: none !important; min-height: 38px !important; height: 38px !important; line-height: 20px !important; caret-color: #3b82f6 !important; }
#chat-input textarea::placeholder { color: #94a3b8 !important; opacity: 1 !important; }
#chat-input textarea:focus { border-color: #3b82f6 !important; background: #fff !important; box-shadow: 0 0 0 3px rgba(59,130,246,0.12) !important; outline: 0 !important; }
.send-btn button { min-width: 66px !important; }

/* ======== Report column — fills rest, full height ======== */
.report-col { flex: 1 1 auto !important; background: #fff !important; border: 1px solid #e2e8f0 !important; border-radius: 14px !important; overflow: hidden !important; box-shadow: 0 1px 3px rgba(15,23,42,0.04) !important; padding: 0 !important; height: 100% !important; display: flex !important; flex-direction: column !important; }
.report-col > * { height: 100% !important; min-height: 0 !important; flex: 1 1 auto !important; }
.report-host, .report-host > * { height: 100% !important; min-height: 0 !important; }
.report-col iframe { width: 100% !important; height: 100% !important; display: block !important; border: 0 !important; border-radius: 0 !important; }

/* Scrollbar */
.chat-wrap::-webkit-scrollbar { width: 8px; }
.chat-wrap::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 4px; }
.chat-wrap::-webkit-scrollbar-thumb:hover { background: #94a3b8; }
"""


def build_ui():
    quick_tiles = ['Sri-Lanka_534068', 'Mekong_774566', 'Paraguay_280900']
    init_chat_html = _render_chat([])
    init_iframe = iframe_srcdoc(PLACEHOLDER_HTML)

    with gr.Blocks(title='Flood Agent', fill_height=True) as demo:
        state = gr.State({})
        messages_state = gr.State([])

        # ===== Top bar — flat structure, all controls inline =====
        with gr.Row(elem_id='topbar'):
            gr.HTML('''<div class="brand">
<span class="logo">🌊</span>Flood Agent<span class="chip">Sentinel-2 · AttUNetGN · Ollama</span>
</div>''')
            tile_input = gr.Textbox(placeholder='Tile ID (e.g. Sri-Lanka_534068)',
                                     show_label=False, container=False,
                                     elem_id='tile-id', lines=1, max_lines=1)
            # Pills (flat — not in a sub-row)
            pill1 = gr.Button(quick_tiles[0], elem_classes='pill')
            pill2 = gr.Button(quick_tiles[1], elem_classes='pill')
            pill3 = gr.Button(quick_tiles[2], elem_classes='pill')
            pill1.click(fn=lambda: gr.update(value=quick_tiles[0]), inputs=None, outputs=tile_input)
            pill2.click(fn=lambda: gr.update(value=quick_tiles[1]), inputs=None, outputs=tile_input)
            pill3.click(fn=lambda: gr.update(value=quick_tiles[2]), inputs=None, outputs=tile_input)
            # Upload — use UploadButton (compact, single button style)
            file_in = gr.UploadButton('📎 Upload GeoTIFF',
                                       file_count='multiple',
                                       file_types=['.tif', '.tiff'],
                                       elem_classes='upload-btn')
            analyze_btn = gr.Button('Analyze', elem_classes='primary-btn')
            clear_btn = gr.Button('Clear', elem_classes='sec-btn')

        # ===== Workspace =====
        with gr.Row(elem_id='workspace'):
            # Chat column (fixed-ish width on left)
            with gr.Column(elem_classes='chat-col', scale=0, min_width=360):
                gr.HTML('''<div class="chat-header">
<div class="title">Conversation</div>
<div class="subtitle">Agent reasoning, tool calls, and follow-up questions appear here.</div>
</div>''')
                chat_html = gr.HTML(value=init_chat_html, elem_classes='chat-wrap')
                with gr.Row(elem_classes='chat-input-bar'):
                    chat_input = gr.Textbox(placeholder='Ask a follow-up…',
                                             show_label=False, container=False, lines=1,
                                             elem_id='chat-input')
                    send_btn = gr.Button('Send', elem_classes='primary-btn send-btn')

            # Report column (fills rest of width, full height)
            with gr.Column(elem_classes='report-col', scale=1):
                report_html = gr.HTML(value=init_iframe, elem_classes='report-host')

        # ========= Handlers =========
        def _wrap(messages):
            return _render_chat(messages)

        def on_analyze(tile_id, messages, state):
            tid = (tile_id or '').strip()
            if not tid:
                err_msgs = (messages or []) + [{'type': 'error', 'text': 'Enter a tile ID (or click a pill / upload a file).'}]
                yield err_msgs, state, _wrap(err_msgs), gr.update()
                return
            for m, s, r in run_analysis(tid, messages or [], state):
                yield m, s, _wrap(m), r

        def on_upload(files, messages, state):
            if not files:
                return (messages or [], state, _wrap(messages or []), gr.update())
            paths = [f.name if hasattr(f, 'name') else f for f in files]
            tid = save_upload(paths)
            if tid is None:
                return (messages or [], state, _wrap(messages or []), gr.update())
            yield from ((m, s, _wrap(m), r) for m, s, r in run_analysis(tid, messages or [], state))

        def on_send(msg, messages, state):
            if not (msg or '').strip():
                yield messages or [], state, _wrap(messages or []), '', gr.update()
                return
            for m, s, r in run_followup(msg.strip(), messages or [], state):
                yield m, s, _wrap(m), '', r

        def on_clear():
            return [], {}, _render_chat([]), iframe_srcdoc(PLACEHOLDER_HTML), '', None

        analyze_btn.click(on_analyze,
                           inputs=[tile_input, messages_state, state],
                           outputs=[messages_state, state, chat_html, report_html])
        tile_input.submit(on_analyze,
                           inputs=[tile_input, messages_state, state],
                           outputs=[messages_state, state, chat_html, report_html])
        file_in.upload(on_upload,
                        inputs=[file_in, messages_state, state],
                        outputs=[messages_state, state, chat_html, report_html])
        send_btn.click(on_send, inputs=[chat_input, messages_state, state],
                        outputs=[messages_state, state, chat_html, chat_input, report_html])
        chat_input.submit(on_send, inputs=[chat_input, messages_state, state],
                           outputs=[messages_state, state, chat_html, chat_input, report_html])
        clear_btn.click(lambda: ([], {}, _render_chat([]), iframe_srcdoc(PLACEHOLDER_HTML), ''),
                         outputs=[messages_state, state, chat_html, report_html, tile_input])

    return demo


if __name__ == '__main__':
    demo = build_ui()
    demo.queue(default_concurrency_limit=4).launch(
        server_name='127.0.0.1', server_port=7860,
        share=False, show_error=True, inbrowser=True,
        css=CUSTOM_CSS,
        allowed_paths=[str(core.OUTPUT_DIR)],
        theme=gr.themes.Soft(primary_hue='slate', neutral_hue='slate',
                              font=[gr.themes.GoogleFont('Inter'), 'system-ui']),
    )

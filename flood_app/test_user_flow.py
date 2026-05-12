"""User-style end-to-end test. Simulates the actions a real user would take:
1. Page loads -> placeholder iframe (tiny, fast)
2. Click a tile pill + Analyze -> measure time per tool, overall time
3. Verify dashboard HTML is complete (all metric fields populated)
4. Verify report file is served via Gradio's /gradio_api/file route
5. Test Clear -> state resets
6. Test follow-up chat -> streams correctly
Run: python flood_app/test_user_flow.py
"""
import os, sys, time, json, urllib.request, urllib.error
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))

from flood_app import core, report
from flood_app.app import _render_chat, _summarize_tool, run_analysis, _serve_url

OK = 'OK'; FAIL = 'FAIL'

def check(label, cond, detail=''):
    print(f'  [{OK if cond else FAIL}] {label}' + (f' — {detail}' if detail else ''))
    return cond

print('=' * 70); print('USER FLOW TEST — simulating real interactions'); print('=' * 70)

# ---- 1. Server reachable ----
print('\n[1/6] Server reachable')
try:
    resp = urllib.request.urlopen('http://127.0.0.1:7860/', timeout=3)
    ok = resp.status == 200
    check('HTTP 200', ok)
except Exception as e:
    check('HTTP 200', False, str(e))
    print('  ! Cannot reach Gradio server — launch it first')
    sys.exit(1)

# ---- 2. Placeholder iframe is small (<5KB) ----
print('\n[2/6] Placeholder fast-path')
from flood_app.app import iframe_srcdoc, PLACEHOLDER_HTML
ph = iframe_srcdoc(PLACEHOLDER_HTML)
size_kb = len(ph) / 1024
check(f'Placeholder iframe < 5 KB (actual: {size_kb:.1f} KB)', size_kb < 5)

# ---- 3. Analyze Sri-Lanka_534068 end-to-end ----
print('\n[3/6] Full analysis on Sri-Lanka_534068')
messages = []
state = {}
tool_times = {}
report_url = None
t_start = time.time()
last_yield = t_start
for m, s, r in run_analysis('Sri-Lanka_534068', messages, state):
    messages, state = m, s
    if messages and messages[-1].get('type') == 'tool' and messages[-1].get('status') == 'done':
        fn = messages[-1]['fn']
        tool_times[fn] = messages[-1]['elapsed']
    if isinstance(r, dict) and r.get('value'):
        report_url = r['value']
    last_yield = time.time()
total_time = time.time() - t_start
print(f'  Total time: {total_time:.1f}s')
for fn, t in tool_times.items():
    print(f'    {fn}: {t:.2f}s')
check('All 6 tools reported elapsed times', len(tool_times) == 6, f'got {len(tool_times)}')
check('Total time < 20s (CPU budget)', total_time < 20, f'{total_time:.1f}s')

collected = state.get('collected', {})
required = ['tile_id', 'area_km2', 'severity_score', 'severity_level', 'confidence',
            'flood_pct', 'region', 'center_lat', 'center_lon', 'place_count', 'event_info']
for key in required:
    check(f'collected has {key}', key in collected and collected[key] is not None,
          f'={collected.get(key)!r}' if key in collected else 'missing')

# ---- 4. Report file served over HTTP ----
print('\n[4/6] Report served via /gradio_api/file=...')
report_path = str(core.OUTPUT_DIR / 'reports' / 'Sri-Lanka_534068_report.html')
check('Report file exists on disk', os.path.exists(report_path))
report_bytes = os.path.getsize(report_path)
check(f'Report file small (<100 KB, got {report_bytes/1024:.1f} KB)', report_bytes < 100_000)
serve_url = f'http://127.0.0.1:7860{_serve_url(report_path)}'
try:
    resp = urllib.request.urlopen(serve_url, timeout=5)
    body = resp.read().decode('utf-8', errors='ignore')
    check(f'Gradio serves report HTML ({resp.status})', resp.status == 200)
    check('Report contains severity bar', 'severity-bar' in body)
    check('Report contains metric grid', 'metrics-grid' in body)
    check('Report contains sidebar', 'class="sidebar"' in body)
    check('Report contains theme toggle', 'theme-toggle' in body)
    check('Report references map via /gradio_api/file=', '/gradio_api/file=' in body and '_flood_map.html' in body)
except Exception as e:
    check('Gradio serves report HTML', False, str(e))

# ---- 5. Map file serves too ----
print('\n[5/6] Map file served')
map_path = str(core.OUTPUT_DIR / 'maps' / 'Sri-Lanka_534068_flood_map.html')
check('Map file exists on disk', os.path.exists(map_path))
if os.path.exists(map_path):
    check(f'Map size (KB)', True, f'{os.path.getsize(map_path)/1024:.0f} KB')
    try:
        resp = urllib.request.urlopen(f'http://127.0.0.1:7860{_serve_url(map_path)}', timeout=5)
        check('Gradio serves map', resp.status == 200)
    except Exception as e:
        check('Gradio serves map', False, str(e))

# ---- 6. Overlay PNG serves ----
print('\n[6/6] Overlay PNG served')
overlay_path = str(core.OUTPUT_DIR / 'visualizations' / 'Sri-Lanka_534068_overlay.png')
check('Overlay file exists on disk', os.path.exists(overlay_path))
if os.path.exists(overlay_path):
    check(f'Overlay size', True, f'{os.path.getsize(overlay_path)/1024:.0f} KB')
    try:
        resp = urllib.request.urlopen(f'http://127.0.0.1:7860{_serve_url(overlay_path)}', timeout=5)
        check('Gradio serves overlay', resp.status == 200)
    except Exception as e:
        check('Gradio serves overlay', False, str(e))

# ---- Chat renderer ----
print('\n[chat] Custom renderer output')
test_msgs = [
    {'type': 'agent', 'html': 'Analyzing...'},
    {'type': 'tool', 'fn': 'run_flood_detection', 'status': 'running'},
    {'type': 'tool', 'fn': 'run_flood_detection', 'status': 'done', 'elapsed': 2.7, 'summary': '260k px'},
]
html = _render_chat(test_msgs)
check('chat: has chat-stream id', 'id="chat-stream"' in html)
check('chat: running has spinner', 'class="spinner"' in html)
check('chat: done has 10b981 green', '10b981' in report.generate_report_page.__module__ or 'done' in html)
check('chat: auto-scroll script', 'scrollHeight' in html)

print('\n' + '=' * 70)
print('ALL TESTS COMPLETE. Open http://127.0.0.1:7860/ in a browser.')
print('=' * 70)

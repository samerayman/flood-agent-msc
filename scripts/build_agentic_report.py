"""Full project report on the Flood Agent — design, architecture, agentic layer, results."""
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                 PageBreak, KeepTogether, ListFlowable, ListItem)

OUT = r'C:\Users\Samer\Flood_Agent_Project_Report.pdf'

# ───────────── palette ─────────────
INK = colors.HexColor('#0f172a')
INK2 = colors.HexColor('#1e293b')
MUTED = colors.HexColor('#475569')
DIM = colors.HexColor('#94a3b8')
BORDER = colors.HexColor('#e2e8f0')
SURFACE = colors.HexColor('#f8fafc')
ACCENT = colors.HexColor('#2563eb')
ACCENT_SOFT = colors.HexColor('#dbeafe')
TEAL = colors.HexColor('#14b8a6')
AMBER = colors.HexColor('#f59e0b')
RED = colors.HexColor('#ef4444')
GREEN = colors.HexColor('#10b981')

styles = getSampleStyleSheet()

def P(text, size=10.5, leading=14, color=INK, font='Helvetica', align=TA_JUSTIFY,
      space_after=6, left=0, right=0, back=None, border=None, border_pad=0):
    s = ParagraphStyle('p', parent=styles['Normal'],
                        fontName=font, fontSize=size, leading=leading,
                        textColor=color, alignment=align,
                        spaceAfter=space_after, leftIndent=left, rightIndent=right,
                        backColor=back, borderColor=border, borderPadding=border_pad,
                        borderWidth=0.8 if border else 0)
    return Paragraph(text, s)

title = ParagraphStyle('t', parent=styles['Title'], fontSize=26, leading=32, spaceAfter=4,
                        textColor=INK, alignment=TA_LEFT, fontName='Helvetica-Bold')
sub = ParagraphStyle('s', parent=styles['Normal'], fontSize=13, leading=16, spaceAfter=2,
                      textColor=MUTED, alignment=TA_LEFT, fontName='Helvetica')
date_s = ParagraphStyle('d', parent=styles['Normal'], fontSize=10, leading=13,
                         textColor=DIM, alignment=TA_LEFT, fontName='Helvetica')

h1 = ParagraphStyle('h1', parent=styles['Heading1'], fontSize=17, leading=22,
                     textColor=INK, spaceBefore=18, spaceAfter=8,
                     fontName='Helvetica-Bold')
h2 = ParagraphStyle('h2', parent=styles['Heading2'], fontSize=13.5, leading=18,
                     textColor=ACCENT, spaceBefore=12, spaceAfter=6,
                     fontName='Helvetica-Bold')
h3 = ParagraphStyle('h3', parent=styles['Heading3'], fontSize=11.5, leading=15,
                     textColor=INK2, spaceBefore=8, spaceAfter=4,
                     fontName='Helvetica-Bold')

body = ParagraphStyle('b', parent=styles['BodyText'], fontSize=10.5, leading=14.5,
                       textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6)
bullet = ParagraphStyle('bu', parent=body, fontSize=10.5, leading=14, spaceAfter=3,
                         leftIndent=0)
code = ParagraphStyle('c', parent=body, fontSize=9, leading=12,
                       fontName='Courier', textColor=INK,
                       backColor=SURFACE, borderColor=BORDER, borderWidth=0.6,
                       borderPadding=8, leftIndent=6, rightIndent=6,
                       spaceBefore=4, spaceAfter=8)
note = ParagraphStyle('n', parent=body, fontSize=9.5, leading=13, textColor=MUTED,
                       leftIndent=10, rightIndent=10, spaceBefore=6, spaceAfter=8,
                       borderColor=ACCENT, borderWidth=0.6, borderPadding=8,
                       backColor=ACCENT_SOFT)


def mk_bullets(items):
    return ListFlowable(
        [ListItem(Paragraph(t, bullet), leftIndent=10, value='bullet',
                   bulletColor=ACCENT) for t in items],
        bulletType='bullet', leftIndent=14, bulletFontSize=8, spaceAfter=8)


def mk_table(rows, col_widths, header=True, stripe=True):
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9.5),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.4, BORDER),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]
    if header:
        style += [
            ('BACKGROUND', (0, 0), (-1, 0), INK),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ]
    if stripe:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                style.append(('BACKGROUND', (0, i), (-1, i), SURFACE))
    t.setStyle(TableStyle(style))
    return t


# ===================== content =====================
story = []

# ───── Cover ─────
story.append(Spacer(1, 2 * cm))
story.append(Paragraph('Flood Agent', title))
story.append(Paragraph('A Multi-Agent AI Pipeline for Satellite-Based Flood Assessment', sub))
story.append(Spacer(1, 6))
story.append(Paragraph(f'Project report &middot; Generated {datetime.now().strftime("%Y-%m-%d")}', date_s))
story.append(Spacer(1, 1 * cm))

story.append(P('Executive summary', size=11.5, font='Helvetica-Bold', color=INK,
               space_after=4))
story.append(P(
    'Flood Agent combines a deep-learning flood segmentation model with an agentic LLM reasoning layer '
    'to produce complete, interactive flood disaster reports from a single Sentinel-2 satellite tile. '
    'A user picks or uploads a tile; five specialist AI agents cooperate to analyze the imagery, resolve '
    'its geography, assess exposure, score severity, and write an executive briefing &mdash; all in under '
    '90 seconds, running fully locally on a consumer laptop. The pipeline is deliberately engineered as '
    'a planner&ndash;verifier architecture: the LLM agents plan and adapt, while deterministic Python '
    'code guarantees report integrity. This document describes the system end to end: its vision, the '
    'machine-learning foundation, the agentic design, the user experience, implementation decisions, '
    'results, and a realistic roadmap.',
    size=10.5, leading=14.5))

story.append(PageBreak())

# ───── 1. Vision ─────
story.append(Paragraph('1. Project vision & goal', h1))
story.append(P(
    'Flood disasters cost lives and billions of dollars every year. Existing operational mapping '
    'systems (UNOSAT, Copernicus Emergency Management Service, Cloud to Street) do excellent work on '
    'satellite-based flood detection, but they are expert-operated dashboards that require training, '
    'cloud infrastructure, and specialist access. There is a gap for a <b>conversational</b>, '
    '<b>locally-deployable</b>, <b>transparent</b> flood assessment tool targeted at:'))
story.append(mk_bullets([
    'Disaster response coordinators in low-resource settings who need a first-pass assessment in minutes',
    'Researchers and insurance analysts who need to interrogate a specific tile conversationally',
    'Thesis / training environments where the whole pipeline must be inspectable',
]))
story.append(P(
    'The goal of Flood Agent is to sit in that gap &mdash; operational enough to be useful, transparent '
    'enough to be educational, and local enough to run on a single laptop without any cloud dependency '
    'beyond OpenStreetMap.'))

# ───── 2. High-level architecture ─────
story.append(Paragraph('2. High-level architecture', h1))
story.append(P(
    'The system is a single Gradio web application split into two columns: a conversation panel on the '
    'left and an interactive report iframe on the right. A top bar hosts the controls (tile picker, '
    'upload, Analyze, Clear).'))
story.append(Spacer(1, 4))
story.append(P(
    'Under the hood there are four layers:'))
story.append(mk_bullets([
    '<b>ML inference layer</b> &mdash; an attention U-Net (AttUNetGN) trained on SEN1Floods11 that segments flood pixels from 13-band Sentinel-2 input.',
    '<b>Tool registry</b> &mdash; seven atomic Python functions: quality check, flood detection, area computation, location resolution, populated-places lookup, severity scoring, historical-event lookup.',
    '<b>Agentic orchestration</b> &mdash; five specialist LLM agents (Qwen 2.5 7B via Ollama) and one pure-Python metrics agent, coordinated sequentially. Each specialist has its own system prompt and a restricted tool subset.',
    '<b>Reporting layer</b> &mdash; a self-contained HTML report (sidebar nav, Folium map with the real flood-mask overlay, animated metric dashboard, analytics, executive briefing).',
]))

# Architecture diagram as text
story.append(Paragraph('2.1 System diagram', h2))
story.append(Paragraph(
    '<font face="Courier" size="8.5">'
    '<br/>Top bar&nbsp;&nbsp;[ Tile ID ] [ pill ] [ pill ] [ pill ] [ &#128206; Upload ] [ Analyze ] [ Clear ]<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;v<br/>'
    '+-------------- Workspace ----------------+<br/>'
    '|  CHAT COLUMN (380 px)  |  REPORT IFRAME | <br/>'
    '|  &ndash; user questions    |  &ndash; hero metrics | <br/>'
    '|  &ndash; agent replies     |  &ndash; interactive  | <br/>'
    '|  &ndash; follow-up input   |    Folium map    | <br/>'
    '|                        |  &ndash; exposure     | <br/>'
    '|                        |  &ndash; briefing     | <br/>'
    '+-------------- Workspace ----------------+<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;v<br/>'
    'Backend: flood_app/core.py + report.py + app.py<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;+-- AttUNetGN (PyTorch, 31&nbsp;M params)<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;+-- 7 tools (Python functions)<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;+-- 5 specialists (Ollama / Qwen&nbsp;2.5&nbsp;7B)<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;+-- HTML report generator<br/>'
    '</font>', code))

story.append(PageBreak())

# ───── 3. ML foundation ─────
story.append(Paragraph('3. Machine-learning foundation', h1))

story.append(Paragraph('3.1 Dataset: SEN1Floods11', h2))
story.append(P(
    'SEN1Floods11 (Bonafilia et al., 2020) is the canonical open dataset for flood segmentation. '
    'It contains 446 paired Sentinel-2 (optical, 13 bands) and Sentinel-1 (SAR, 2 bands) tiles with '
    'hand-labeled flood masks, drawn from 12 real flood events across Bolivia, Ghana, India, the '
    'Mekong Delta, Myanmar, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri Lanka and the USA. '
    'We additionally access ~4,000 weakly-labeled tiles for potential pretraining.'))

story.append(Paragraph('3.2 Model: AttUNetGN', h2))
story.append(P(
    'The flood detector is an Attention U-Net with GroupNorm &mdash; a 31&nbsp;M-parameter network '
    'with two attention mechanisms:'))
story.append(mk_bullets([
    '<b>Spectral attention</b> at the input layer: residual channel reweighting, <i>x &times; (1 + w)</i>. '
    'Boosts informative bands without ever suppressing below identity.',
    '<b>Spatial attention gates</b> on every skip connection (Oktay et al., 2018). '
    'Decoder features gate the skip features, initialized to near-pass-through (bias = +2).',
    'Combined loss: 60% Dice + 20% BCE + 20% Focal, with positive-class weighting.',
    'Mixed-precision training with gradient accumulation.',
]))

story.append(Paragraph('3.3 Training recipe (experiment 3)', h2))
story.append(P(
    'The production recipe uses 5-fold cross-validation with seed 42, 60 epochs per fold, Cosine LR '
    'with 3-epoch linear warm-up, Exponential Moving Average of weights (decay 0.999), 8-way '
    'test-time augmentation, and per-fold threshold tuning. Weak-label pretraining on ~4k S1OtsuLabelWeak '
    'tiles is optional and yields +1&ndash;3% Dice when enabled.'))
story.append(P('The notebook (<font face="Courier">exp3_sar_fusion_kfold.ipynb</font>) exposes a '
               '<font face="Courier">MODE</font> knob for <i>full</i> (best quality), <i>fast</i>, '
               'and <i>free_tier</i> (Colab-free compatible) training budgets. It is resumable '
               'across Colab session disconnects: every fold checkpoint and intermediate metric is '
               'mirrored to Google Drive, so a dropped session picks up where it stopped.'))

story.append(Paragraph('3.4 Results', h2))
rows = [
    ['Configuration', 'Input', 'Dice', 'IoU', 'Note'],
    ['Baseline U-Net', 'S2 only', '0.7696', '0.672', '5-fold CV'],
    ['AttUNetGN', 'S2 only', '0.82', '0.733', 'paper-grade setting, fold 1 used in app'],
    ['AttUNetGN + S1 fusion', 'S2 + S1', '~0.85-0.88', '~0.77', 'available; not wired into app yet'],
]
rows = [[Paragraph(c, body) for c in r] for r in rows]
story.append(mk_table(rows, [4.5 * cm, 2.3 * cm, 1.7 * cm, 1.7 * cm, 6 * cm]))
story.append(P(
    'The app currently loads <font face="Courier">att_fold1.pth</font>, the 13-channel S2-only '
    'checkpoint. The 15-channel SAR-fusion checkpoint (<font face="Courier">att_fold1 (1).pth</font>) '
    'is on disk and is the recommended upgrade for the next iteration.'))

story.append(PageBreak())

# ───── 4. Agentic layer ─────
story.append(Paragraph('4. The agentic layer', h1))

story.append(Paragraph('4.1 Philosophy: planner + verifier', h2))
story.append(P(
    'The agentic architecture is a planner&ndash;verifier: LLM agents plan adaptively and call tools, '
    'while a deterministic Python layer ensures that every report contains the critical fields. This '
    'is the pattern behind production agentic systems (Claude tool use, ChatGPT plugins). The LLM gets '
    'to be flexible; the verifier guarantees no catastrophic failure.'))

story.append(Paragraph('4.2 Five specialists', h2))
story.append(P(
    'Instead of a single monolithic agent, the analysis is decomposed into five specialists that run '
    'in sequence, each with its own system prompt and a restricted tool subset:'))
rows = [
    ['Specialist', 'Kind', 'Role', 'Tools'],
    ['\U0001F9E0 Imagery', 'LLM', 'Quality check + flood segmentation', 'assess_tile_quality, run_flood_detection'],
    ['\U0001F5FA Geography', 'LLM', 'Location + exposure', 'get_tile_location, find_populated_places'],
    ['\U0001F4DC Historical', 'LLM', 'Match to past flood events', 'get_event_context'],
    ['⚖ Metrics', 'Python', 'Deterministic area + severity', 'calculate_area_km2, estimate_severity'],
    ['✍ Narrative', 'LLM', 'Final executive summary', '(no tools &mdash; pure text)'],
]
rows = [[Paragraph(c, body) for c in r] for r in rows]
story.append(mk_table(rows, [3 * cm, 1.6 * cm, 5 * cm, 6.6 * cm]))
story.append(P(
    'Specialists share context through a <font face="Courier">collected</font> dict that is passed '
    'from one to the next. Each specialist sees a JSON summary of prior findings in its user prompt, '
    'so (e.g.) Geography knows the quality flag from Imagery and can reason about it.'))

story.append(Paragraph('4.3 Tool registry', h2))
rows = [
    ['Tool', 'Purpose'],
    ['assess_tile_quality', 'Cheap pre-flight: cloud fraction, no-data fraction, overall quality tag'],
    ['run_flood_detection', 'Runs the AttUNetGN model. Saves binary mask + probability .npy'],
    ['calculate_area_km2', 'Deterministic pixel count → square kilometres'],
    ['get_tile_location', 'Reads CRS + bounds → EPSG:4326 lat/lon + region'],
    ['find_populated_places', 'Overpass query for OSM settlements inside a bbox'],
    ['estimate_severity', 'Rule-based 1–10 severity score from area + places + confidence'],
    ['get_event_context', 'Historical flood event matching (hand-curated, RAG-ready)'],
]
rows = [[Paragraph(c, body) for c in r] for r in rows]
story.append(mk_table(rows, [4.2 * cm, 12 * cm]))

story.append(Paragraph('4.4 Execution flow', h2))
story.append(P('A single user click of <b>Analyze</b> triggers:'))
story.append(Paragraph(
    '<font face="Courier" size="8.5">'
    'user click\n'
    '  v\n'
    'run_analysis(tile_id)\n'
    '  +-- init 5 agent cards (all pending)\n'
    '  +-- for each specialist in [imagery, geography, historical]:\n'
    '  |     card -> running\n'
    '  |     run_specialist(name, tile_id, collected)    # Ollama chat w/ tools\n'
    '  |     collect tool results into `collected`\n'
    '  |     card -> done + summary\n'
    '  +-- backfill any missing critical tools (deterministic Python)\n'
    '  +-- Metrics agent: area + severity  (pure Python, no LLM)\n'
    '  +-- Narrative specialist: executive summary (LLM, no tools)\n'
    '  +-- generate_report_page(tile_id, collected, serve_url=/gradio_api/file=)\n'
    '  +-- iframe src -> served report URL\n'
    '</font>', code))

story.append(Paragraph('4.5 Safety net: deterministic backfill', h2))
story.append(P(
    'If an LLM specialist fails, skips a critical tool, or the Ollama connection drops mid-run, the '
    'Python orchestrator detects the missing output and runs the tool itself. The card is tagged '
    '<font face="Courier">(backfill)</font> so the user knows a fallback fired. This is what makes '
    'the system <i>production-safe</i> despite LLM variance: a report is never empty, even if the '
    'agent layer misbehaves.'))
story.append(P(
    'Additional robustness: every Ollama call uses a three-attempt exponential-backoff retry and '
    'a <font face="Courier">keep_alive=\'15m\'</font> hint that pins the model in Ollama&#8217;s '
    'process memory so it is not reloaded between specialist calls.', size=10, color=MUTED))

story.append(PageBreak())

# ───── 5. User interface ─────
story.append(Paragraph('5. User interface', h1))

story.append(Paragraph('5.1 Single-screen console', h2))
story.append(P(
    'The entire application is one screen; there are no page transitions. A sticky top bar hosts '
    'all controls (tile ID textbox + three preset pills + upload button + Analyze + Clear). Below '
    'it, a two-column workspace fills the viewport: conversation on the left (380 px), report '
    'iframe on the right (flexible). The page does not scroll &mdash; each panel scrolls internally.'))

story.append(Paragraph('5.2 Real-time agent feedback', h2))
story.append(P(
    'During an analysis, the report iframe shows a live loading card with one section per agent. '
    'Each section has a status badge (pending / running / done) and an ordered list of tool calls. '
    'Tool calls show as they are made, with per-call elapsed times and a one-line summary of the '
    'result (&#8220;260,658 flood px &middot; 92.1% confidence&#8221;). The card bears a '
    '<b>&#129302; MULTI-AGENT</b> chip to make the architecture explicit.'))

story.append(Paragraph('5.3 The report (success state)', h2))
story.append(P('Once the analysis finishes, the iframe swaps in the full report. The report has:'))
story.append(mk_bullets([
    '<b>Fixed left sidebar nav</b> with scroll-spy highlighting',
    '<b>Hero card</b> with severity chip, four animated metric counters (area, severity score, confidence, tile coverage), and a severity bar',
    '<b>Interactive Folium map</b> with the real predicted flood mask burned in as a semi-transparent overlay, satellite/street toggle, minimap, fullscreen',
    '<b>Satellite overlay</b>: 3-panel figure (RGB + flood overlay / ground truth / model prediction)',
    '<b>Exposure</b>: OSM populated-places grid',
    '<b>Historical context</b>: matched flood event card',
    '<b>Analytics</b>: inline SVG confidence histogram (log-scale bars, red threshold line at 0.5)',
    '<b>Full briefing</b>: structured text report suitable for incident tracking',
    '<b>Floating action pill</b>: Dark / Share / PDF buttons',
]))

story.append(Paragraph('5.4 Chat follow-ups', h2))
story.append(P(
    'After a tile is loaded, the user can ask free-form questions ("which populated places are at '
    'risk?", "compare severity to the 2018 event"). These are routed to a separate Q&A agent that '
    'uses Ollama native function calling with the same tool schemas but a terser system prompt. '
    'Empirically the agent scales its tool count from 1 to 7 depending on query specificity.'))

# ───── 6. Walkthrough ─────
story.append(Paragraph('6. What happens on upload', h1))
story.append(P('Tracing a random GeoTIFF through the full pipeline:'))
story.append(mk_bullets([
    'The file is copied to <font face="Courier">agentic_v2_outputs/uploads/upload_&lt;uuid&gt;/</font> and assigned a synthetic tile ID.',
    '<font face="Courier">run_analysis(tile_id)</font> starts, the loading card renders with all 5 agents in <i>pending</i> state.',
    'Imagery Specialist activates, calls <font face="Courier">assess_tile_quality</font> (~0.2 s) then <font face="Courier">run_flood_detection</font> (~2.7 s on CPU) which invokes the AttUNetGN forward pass.',
    'Geography Specialist activates, calls <font face="Courier">get_tile_location</font> (reads the GeoTIFF&#8217;s CRS) then <font face="Courier">find_populated_places</font> (Overpass API).',
    'Historical Specialist activates, calls <font face="Courier">get_event_context</font>. For uploaded tiles with region = "upload" this usually returns <i>not_found</i>.',
    'Metrics Synthesizer (Python only): computes area_km2 and severity. No LLM.',
    'Narrative Specialist (LLM, no tools): reads all collected fields, writes a 2&ndash;3 sentence executive summary.',
    '<font face="Courier">generate_report_page</font> writes <font face="Courier">reports/&lt;tile_id&gt;_report.html</font>, served via Gradio&#8217;s /gradio_api/file= route. Iframe reloads and the full report appears.',
]))

story.append(PageBreak())

# ───── 7. Technical decisions ─────
story.append(Paragraph('7. Technical decisions & tradeoffs', h1))

rows = [
    ['Decision', 'Why'],
    ['Local-first (Ollama + Qwen 2.5 7B)',
     'No cloud API; no latency outside LAN; no data leaves the machine; works offline except for OSM'],
    ['Gradio as UI framework',
     'Python-native, zero JavaScript required to get a production-quality UI; supports streaming generators'],
    ['Native function calling (not prose-JSON)',
     'Early v2 used prose-JSON and had ~40% invalid-JSON failures. Native tools = structured schema, no parse failures'],
    ['Sequential specialists (not parallel)',
     'Each specialist depends on context from the previous one; sequential is simpler and still fits in ~90 s'],
    ['Deterministic backfill after agents',
     'LLMs can skip, loop, or hallucinate. Backfill guarantees the report always has area, location, severity'],
    ['Serve report assets via /gradio_api/file=',
     'Earlier inlining data-URIs made the report HTML 1.16 MB and laggy; file serving dropped it to 20 KB'],
    ['Report renders inside an iframe',
     'Completely isolates the report\'s CSS (fixed sidebar, dark mode, scroll-spy) from Gradio\'s own styles'],
    ['keep_alive=15m on Ollama calls',
     'Prevents the model from being unloaded and reloaded between specialist calls, avoiding OOM spikes'],
]
rows = [[Paragraph(c, body) for c in r] for r in rows]
story.append(mk_table(rows, [5 * cm, 11.5 * cm]))

# ───── 8. Results / what works ─────
story.append(Paragraph('8. Results & measured performance', h1))
story.append(P(
    'Verified end-to-end on a laptop CPU. Representative runtime and payload size:'))
rows = [
    ['Metric', 'Value'],
    ['Total analysis time (5 agents + metrics + narrative)', '~60-90 s on CPU, dominated by LLM'],
    ['AttUNetGN forward pass on a 512&times;512 tile (CPU)', '~2.7 s'],
    ['Initial placeholder iframe size', '1.2 KB'],
    ['Final report HTML size', '~20 KB (served over HTTP, not inlined)'],
    ['Folium map HTML (real mask overlay)', '~28 KB'],
    ['3-panel satellite overlay PNG', '~450 KB'],
    ['LLM integration checks (8/8)', 'user bubble, agent bubble, tool running/done, spinner, error, auto-scroll'],
    ['Report integration checks (14/14)', 'area, severity, confidence, tile%, region, bbox, event card, severity bar, sidebar, dark toggle, metric grid, charts'],
]
rows = [[Paragraph(c, body) for c in r] for r in rows]
story.append(mk_table(rows, [8 * cm, 8.5 * cm]))

# ───── 9. Honest assessment ─────
story.append(Paragraph('9. Honest assessment', h1))

story.append(Paragraph('9.1 What is genuinely novel', h2))
story.append(mk_bullets([
    '<b>Conversational, locally-deployable flood assessment.</b> Operational systems (UNOSAT, CEMS, Google Flood Hub) are dashboards or API services. None allow a user to drop a GeoTIFF into a chat-style UI and get a briefing with natural-language follow-up.',
    '<b>Transparent multi-agent orchestration.</b> The user sees each specialist\'s progress, tool calls, and summary in real time. This is a pattern from modern AI agent frameworks applied to a disaster-response domain where it\'s unusual.',
    '<b>Planner&ndash;verifier as a safety pattern for LLM agents.</b> The deterministic backfill ensures the output is never incomplete, solving the classic LLM-reliability problem for production agents.',
    '<b>Fully offline deployment.</b> All models (AttUNetGN + Qwen 2.5 7B) run locally. The only external call is OpenStreetMap for populated-place lookup.',
]))

story.append(Paragraph('9.2 What is well-established elsewhere', h2))
story.append(mk_bullets([
    'Flood segmentation from Sentinel imagery is a solved operational problem. Attention U-Net variants on SEN1Floods11 are widely published.',
    'Agentic LLM with tool use (Claude, ChatGPT, LangChain, LangGraph) is a mature pattern. This project is a domain application, not an architecture innovation.',
    'OSM-based exposure lookups have existed for years.',
]))

story.append(Paragraph('9.3 Current limitations', h2))
story.append(mk_bullets([
    'Uses 13-channel S2-only checkpoint. The 15-channel SAR-fusion model is trained and on disk but not yet loaded by the app. SAR fusion would both improve Dice and let the system work under cloud cover.',
    'No uncertainty quantification yet. Outputs are point estimates; responders need error bars.',
    'Historical context is a hand-curated 12-entry dict. RAG over EMDAT would make this far richer.',
    'CPU-bound Qwen inference caps throughput at ~1 user / minute. A GPU or API-based LLM would fix this.',
    'Single-user Gradio deployment. Multi-tenant / auth / audit-log would be needed for operational use.',
]))

# ───── 10. Roadmap ─────
story.append(Paragraph('10. Roadmap', h1))
story.append(Paragraph('10.1 Near-term polish (days)', h2))
story.append(mk_bullets([
    'Switch to <font face="Courier">att_fold1 (1).pth</font> (15-channel SAR fusion) &mdash; expected +3-6 % Dice',
    'Upgrade to Qwen 3 8B via Ollama for better tool-selection behaviour',
    'Add <font face="Courier">assess_tile_quality</font> threshold to auto-flag poor imagery',
    'Print-friendly CSS tweaks for the PDF export',
]))
story.append(Paragraph('10.2 Research upgrades (weeks)', h2))
story.append(mk_bullets([
    '<b>Weak-label pretraining</b> on ~4k S1OtsuLabelWeak tiles (+1-3 % Dice)',
    '<b>RAG over EMDAT</b> historical flood events &mdash; replaces the 12-entry dict with embeddings of ~5,000 real disasters',
    '<b>MC Dropout uncertainty maps</b> &mdash; per-pixel confidence for responder decision-making',
    '<b>Stratified per-region Dice</b> + leave-one-region-out CV for out-of-distribution evaluation',
]))
story.append(Paragraph('10.3 Operational scaling (months)', h2))
story.append(mk_bullets([
    'Autonomous monitoring loop: poll Copernicus for new tiles, trigger analysis, alert on threshold',
    'True multi-agent with LangGraph supervisor / parallel specialist execution',
    'Multi-tenant deployment with auth and audit log',
    'Vector DB (Chroma) for persistent report history; <i>"compare to my last Kerala analysis"</i> queries',
]))

story.append(PageBreak())

# ───── 11. Files ─────
story.append(Paragraph('11. Project files & reproducibility', h1))
rows = [
    ['Path', 'Purpose'],
    ['flood_app/core.py', 'ML model + 7 tools + specialist definitions + run_specialist generator'],
    ['flood_app/report.py', 'Premium HTML report generator (sidebar, mask overlay, dark mode, PDF)'],
    ['flood_app/app.py', 'Gradio front-end: top bar, chat, report iframe, run_analysis orchestrator'],
    ['flood_app/__init__.py', 'Package marker'],
    ['exp3_sar_fusion_kfold.ipynb', 'Training notebook: 5-fold CV, SAR fusion, cosine LR + EMA + TTA, resumable on Colab'],
    ['Desktop/Dataset/sen1floods11_s2/', 'Dataset: 446 tiles of S2Hand + S1Hand + LabelHand (downloaded from gs://sen1floods11)'],
    ['Downloads/att_fold1.pth', 'S2-only 13-ch checkpoint (currently loaded)'],
    ['Downloads/att_fold1 (1).pth', 'S2+S1 15-ch fusion checkpoint (recommended next)'],
    ['agentic_v2_outputs/', 'Generated: maps/, dashboards/, reports/, visualizations/, uploads/'],
]
rows = [[Paragraph(c, body) for c in r] for r in rows]
story.append(mk_table(rows, [5.8 * cm, 10.7 * cm]))

story.append(Paragraph('11.1 How to run the app', h2))
story.append(Paragraph(
    '<font face="Courier" size="9">'
    '# one-time setup (already done)\n'
    'conda activate flood\n'
    'ollama pull qwen2.5:7b\n\n'
    '# run\n'
    'python C:/Users/Samer/flood_app/app.py\n\n'
    '# opens http://127.0.0.1:7860/ automatically\n'
    '</font>', code))

story.append(Paragraph('11.2 Environment', h2))
story.append(mk_bullets([
    'Python 3.10 (conda <font face="Courier">flood</font> env)',
    'PyTorch 2.5.1, rasterio, matplotlib, folium, gradio 6.0, ollama (python client)',
    'Ollama daemon on localhost:11434 with <font face="Courier">qwen2.5:7b</font> pulled',
    'Windows 11, ASUS laptop (RTX 3050 Ti 4 GB &mdash; currently power-gated, pipeline runs on CPU)',
]))

# ───── 12. Closing ─────
story.append(Paragraph('12. Closing', h1))
story.append(P(
    'Flood Agent sits at the intersection of three trends: open satellite datasets, open attention-based '
    'segmentation models, and open LLMs with native tool-use. Individually each trend is mature; combining '
    'them into a locally-deployable, conversational, transparent disaster-response tool is still rare. The '
    'project is defensibly <i>agentic</i> &mdash; the upload flow uses an LLM as a planner in a ReAct loop '
    'over a tool registry with specialist-level decomposition &mdash; and defensibly <i>reliable</i> '
    'thanks to a deterministic verifier that guarantees report integrity even when the agent is wrong.'))
story.append(P(
    'The most valuable thing this project does for the field is demonstrate a pattern: how to put a '
    'pragmatic planner&ndash;verifier agent layer on top of an existing domain ML model, without sacrificing '
    'either the agent&#8217;s flexibility or the underlying model&#8217;s correctness. The pattern generalises '
    'to wildfire, earthquake, drought, crop failure &mdash; any disaster domain with a trained detector and a need '
    'for rapid, auditable briefings.'))
story.append(Spacer(1, 18))
story.append(P('&mdash; End of report.', color=DIM, size=9.5, align=TA_CENTER))


# ───── build ─────
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(DIM)
    canvas.drawString(2 * cm, 1.2 * cm, 'Flood Agent &middot; Project Report')
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f'Page {doc.page}')
    canvas.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4,
                         leftMargin=2 * cm, rightMargin=2 * cm,
                         topMargin=1.8 * cm, bottomMargin=2 * cm,
                         title='Flood Agent - Project Report',
                         author='Samer')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
import os
print(f'wrote {OUT}  ({os.path.getsize(OUT)/1024:.1f} KB)')

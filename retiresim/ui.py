"""
ui.py

HTML and CSS for the web page. Streamlit's own widgets handle input; this
module supplies the parts Streamlit cannot: the stylesheet, the "100
futures" hero, the key-number strip, and notices. Functions return plain
strings so they can be tested without running Streamlit.

Streamlit renders markdown, so every HTML string here is built on ONE line
with no indentation and no blank lines (indented or blank-separated HTML
would be turned into a code block).
"""
from __future__ import annotations

import html

import numpy as np

from retiresim.report import format_currency, outlook_detail, outlook_label

TOKENS = {
    "page": "#edf2ef", "surface": "#ffffff", "ink": "#10221f", "ink2": "#42574f",
    "muted": "#7b8c85", "line": "#d3dfd9", "blue": "#12705c", "blue_deep": "#0a3d34",
    "blue_soft": "#dff1ea", "good": "#1f9d6b", "warn": "#f4a62a", "bad": "#e4572e",
    "dark": "#0b2f2a", "dark2": "#123f38", "mint": "#6fdcb8",
}


def css() -> str:
    t = TOKENS
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Figtree:wght@400;500;600;700;800&display=swap');
:root{{--page:{t['page']};--surface:{t['surface']};--ink:{t['ink']};--ink2:{t['ink2']};--muted:{t['muted']};
--line:{t['line']};--blue:{t['blue']};--blue-deep:{t['blue_deep']};--blue-soft:{t['blue_soft']};
--good:{t['good']};--warn:{t['warn']};--bad:{t['bad']};--dark:{t['dark']};--dark2:{t['dark2']};--mint:{t['mint']};
--serif:'Fraunces',Georgia,'Times New Roman',serif;color-scheme:light;}}
html,body,[class*="css"],.stApp,.stMarkdown,button,input,textarea,select{{font-family:'Figtree',system-ui,-apple-system,'Segoe UI',sans-serif!important;}}
.stApp{{background:var(--page);color:var(--ink);}}
header[data-testid="stHeader"]{{background:transparent;}}
#MainMenu,footer{{visibility:hidden;}}
.block-container{{padding-top:1.6rem;padding-bottom:5rem;max-width:1200px;}}
:where(.stApp) :where(p,li,span,label){{color:var(--ink);}}
.stApp [data-testid="stWidgetLabel"] p,.stApp label p,.stApp [data-testid="stCaptionContainer"] *{{color:var(--ink2)!important;}}
/* ---------- sidebar: dark control panel ---------- */
section[data-testid="stSidebar"]{{background:var(--dark);border-right:0;}}
section[data-testid="stSidebar"] .block-container{{padding-top:1.2rem;}}
[data-testid="stSidebarContent"]{{overscroll-behavior:contain;scrollbar-width:thin;scrollbar-color:#2f6b60 transparent;}}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{{gap:.75rem;}}
section[data-testid="stSidebar"] [data-testid="stForm"]{{border:0!important;padding:0!important;}}
section[data-testid="stSidebar"] :is(p,li,span,label,summary,small){{color:#d8ebe4;}}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,section[data-testid="stSidebar"] label p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{{color:#bcd7ce!important;font-weight:500;font-size:.86rem;}}
section[data-testid="stSidebar"] [data-testid="stExpander"]{{background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.1);border-radius:16px;box-shadow:none;}}
section[data-testid="stSidebar"] [data-testid="stExpander"] details{{border:0;border-radius:16px;}}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,section[data-testid="stSidebar"] [data-testid="stExpander"] summary *{{color:#fff!important;font-weight:700;}}
section[data-testid="stSidebar"] [data-testid="stExpanderDetails"]{{padding-top:.3rem;}}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,section[data-testid="stSidebar"] [data-testid="stExpander"] details[open]>summary{{background:transparent!important;}}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover{{background:rgba(255,255,255,.06)!important;}}
section[data-testid="stSidebar"] [data-baseweb="input"],section[data-testid="stSidebar"] [data-baseweb="base-input"],
section[data-testid="stSidebar"] [data-baseweb="select"]>div{{background:#fff!important;border:1px solid transparent!important;border-radius:12px!important;}}
section[data-testid="stSidebar"] [data-testid="stSlider"] *{{color:#d8ebe4!important;}}
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg{{color:#8fb9ac!important;}}
section[data-testid="stSidebar"] .stButton button,section[data-testid="stSidebar"] .stDownloadButton button{{background:rgba(255,255,255,.08);color:#fff;border:1px solid rgba(255,255,255,.16);}}
section[data-testid="stSidebar"] .stButton button *,section[data-testid="stSidebar"] .stDownloadButton button *{{color:#fff!important;}}
section[data-testid="stSidebar"] .stButton button:hover,section[data-testid="stSidebar"] .stDownloadButton button:hover{{background:rgba(255,255,255,.16);border-color:var(--mint);box-shadow:none;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{{background:#fff!important;border:1px dashed #9db8af!important;border-radius:12px;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *{{color:#10221f!important;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small{{color:#42574f!important;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{{background:#fff!important;border:1px solid #12705c!important;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button *{{color:#12705c!important;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] *{{color:#d8ebe4!important;}}
section[data-testid="stSidebar"] .rs-field-error{{color:#ffb9a3;}}
section[data-testid="stSidebar"] hr{{border-color:rgba(255,255,255,.12);}}
[class*="st-key-FormSubmitter-plan_form"]{{position:sticky;bottom:0;z-index:5;width:100%;background:linear-gradient(rgba(11,47,42,0),var(--dark) 38%);padding:1.6rem 0 .8rem;}}
[class*="st-key-FormSubmitter-plan_form"] [data-testid="stFormSubmitButton"],[class*="st-key-FormSubmitter-plan_form"] button{{width:100%;}}
div[data-testid="stFormSubmitButton"] button{{background:var(--mint);border:0;border-radius:14px;padding:.7rem 0;font-weight:800;font-size:1rem;}}
div[data-testid="stFormSubmitButton"] button,div[data-testid="stFormSubmitButton"] button *{{color:#06241e!important;}}
div[data-testid="stFormSubmitButton"] button:hover{{background:#8ee8c9;}}
section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"],section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button{{width:100%;}}
section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button{{background:var(--mint);border:0;}}
.rs-brand{{display:flex;align-items:center;gap:.65rem;margin:0 0 .5rem;}}
.rs-mark{{width:30px;height:30px;border-radius:50%;background:var(--mint);display:grid;grid-template-columns:repeat(3,1fr);gap:2px;padding:7px;box-sizing:border-box;}}
.rs-mark i{{background:var(--dark);border-radius:50%;display:block;}}
.rs-mark i:nth-child(2n){{opacity:.45;}}
.rs-name{{font-family:var(--serif);font-weight:600;font-size:1.45rem;letter-spacing:-.01em;color:#fff;}}
.rs-tag{{color:#a9c9be!important;font-size:.9rem;margin:0 0 .9rem;line-height:1.4;}}
section[data-testid="stSidebar"] .rs-tag{{color:#a9c9be;}}
/* ---------- main page ---------- */
.rs-top{{display:flex;justify-content:space-between;align-items:center;gap:1rem;margin:0 0 1.2rem;}}
.rs-top .t{{color:var(--ink2);font-size:.95rem;font-weight:600;}}
.rs-chip{{display:inline-flex;align-items:center;gap:.55rem;background:var(--surface);border:1px solid var(--line);border-radius:999px;padding:.3rem .95rem .3rem .35rem;font-size:.88rem;font-weight:600;color:var(--ink);}}
.rs-chip.guest{{padding:.35rem .95rem;color:var(--ink2);font-weight:500;}}
.rs-av{{width:26px;height:26px;border-radius:50%;background:var(--blue);color:#fff;display:inline-grid;place-items:center;font-size:.78rem;font-weight:700;}}
.rs-side-user{{display:flex;align-items:center;gap:.6rem;background:rgba(255,255,255,.08);border-radius:14px;padding:.6rem .8rem;margin:.2rem 0 .6rem;}}
.rs-side-user .n{{font-weight:700;color:#fff;line-height:1.15;}}
.rs-side-user .s{{font-size:.78rem;color:#a9c9be;}}
.rs-side-user .rs-av{{background:var(--mint);color:var(--dark);}}
.rs-hero{{background:radial-gradient(120% 140% at 100% 0%,#17584d 0%,var(--dark) 55%);border-radius:28px;padding:42px 40px;display:flex;flex-wrap:wrap;gap:32px 40px;align-items:center;box-shadow:0 18px 40px rgba(11,47,42,.22);}}
.rs-hero>div:first-child{{flex:1 1 300px;min-width:0;}}
.rs-hero>div:last-child{{flex:0 1 300px;min-width:240px;margin:0 auto;}}
.stApp .rs-hero h1,.stApp .rs-hero h1 *{{color:#fff!important;}}
.stApp .rs-hero h1{{font-family:var(--serif);font-size:3.1rem;line-height:1.06;font-weight:600;letter-spacing:-.02em;margin:0 0 1rem;color:#fff;padding:0;}}
.stApp .rs-hero p{{margin:.35rem 0;color:#b9d6cc!important;font-size:1.04rem;line-height:1.55;max-width:46ch;}}
.stApp .rs-badge{{color:#fff;}}
.rs-badge{{display:inline-flex;align-items:center;gap:.5rem;font-weight:700;font-size:.88rem;border-radius:999px;padding:.32rem .9rem .32rem .65rem;margin-bottom:1.1rem;background:rgba(255,255,255,.1);color:#fff;}}
.rs-badge b{{width:.62rem;height:.62rem;border-radius:50%;display:inline-block;}}
.rs-strong b{{background:var(--mint);}}.rs-moderate b{{background:var(--warn);}}.rs-risk b{{background:#ff7a59;}}
.rs-grid{{display:grid;grid-template-columns:repeat(10,1fr);gap:7px;}}
.rs-grid i{{aspect-ratio:1;border-radius:50%;background:var(--mint);display:block;}}
.rs-grid i.x{{background:#ff7a59;}}
.rs-key{{display:flex;gap:1.2rem;margin-top:1rem;font-size:.84rem;color:#b9d6cc;}}
.stApp .rs-key span{{display:inline-flex;align-items:center;gap:.45rem;color:#b9d6cc;}}
.rs-key i{{width:.75rem;height:.75rem;border-radius:50%;background:var(--mint);display:inline-block;}}
.rs-key i.x{{background:#ff7a59;}}
.rs-strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:14px;margin:14px 0 1.6rem;}}
.rs-stat{{background:var(--surface);border-radius:22px;padding:22px 24px;box-shadow:0 1px 2px rgba(16,34,31,.05),0 10px 26px rgba(16,34,31,.06);}}
.rs-stat .l{{color:var(--ink2);font-size:.86rem;font-weight:600;margin-bottom:.35rem;}}
.rs-stat .v{{font-family:var(--serif);font-size:clamp(1.5rem,2.1vw,2.1rem);overflow-wrap:anywhere;font-weight:600;letter-spacing:-.02em;color:var(--blue-deep);line-height:1.1;}}
.rs-stat .n{{color:var(--muted);font-size:.8rem;margin-top:.4rem;}}
.rs-note{{border-radius:16px;padding:.85rem 1.1rem;font-size:.94rem;margin:.6rem 0;line-height:1.5;}}
.rs-note.info{{background:var(--blue-soft);color:var(--blue-deep);}}
.rs-note.warn{{background:#fff0d1;color:#6b4800;}}
.rs-note.bad{{background:#fde3da;color:#7d2310;}}
.rs-field-error{{color:#b3341a;font-size:.8rem;margin:-.45rem 0 .1rem;font-weight:600;}}
.rs-h{{font-family:var(--serif);font-size:1.6rem;font-weight:600;letter-spacing:-.015em;margin:1.6rem 0 .25rem;color:var(--ink);}}
.rs-sub{{color:var(--ink2);font-size:.97rem;margin:0 0 .9rem;max-width:70ch;}}
.rs-panel{{background:var(--surface);border-radius:22px;padding:20px 22px;margin:.5rem 0 1rem;box-shadow:0 1px 2px rgba(16,34,31,.05),0 10px 26px rgba(16,34,31,.06);}}
div[data-testid="stMetric"]{{background:var(--surface);border:0;border-radius:18px;padding:14px 18px;box-shadow:0 1px 2px rgba(16,34,31,.05),0 8px 22px rgba(16,34,31,.05);}}
div[data-testid="stExpander"]{{border:1px solid var(--line);border-radius:16px;background:var(--surface);}}
.stApp [data-testid="stExpander"] summary,.stApp [data-testid="stExpander"] summary *{{font-weight:600;}}
/* tabs as pills */
[data-testid="stTabs"]>div:first-child{{position:sticky;top:0;z-index:20;background:var(--page);padding:.45rem 0 .55rem;}}
div[data-testid="stTabs"] [data-baseweb="tab-list"]{{gap:.35rem;border-bottom:0;background:transparent;}}
div[data-testid="stTabs"] [data-baseweb="tab-border"],div[data-testid="stTabs"] [data-baseweb="tab-highlight"]{{display:none;}}
div[data-testid="stTabs"] [data-baseweb="tab"]{{height:42px;padding:0 18px;font-weight:700;color:var(--ink2);border-radius:999px;background:transparent;}}
div[data-testid="stTabs"] [data-baseweb="tab"]:hover{{background:rgba(18,112,92,.1);}}
div[data-testid="stTabs"] [aria-selected="true"]{{background:var(--dark);}}
div[data-testid="stTabs"] [aria-selected="true"],div[data-testid="stTabs"] [aria-selected="true"] *{{color:#fff!important;}}
div[data-testid="stRadio"] [role="radiogroup"][aria-orientation="horizontal"]{{gap:.35rem;flex-wrap:wrap;}}
/* fields and buttons */
.stDownloadButton button{{border-radius:12px;font-weight:700;}}
.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],.stApp [data-baseweb="select"]>div,.stApp textarea{{background:#fff!important;border-color:var(--line)!important;border-radius:12px!important;}}
.stApp input,.stApp textarea{{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;caret-color:var(--blue);font-weight:500;}}
.stApp [data-baseweb="select"] *{{color:var(--ink)!important;}}
.stApp [data-baseweb="input"]:focus-within,.stApp [data-baseweb="select"]>div:focus-within{{border-color:var(--blue)!important;box-shadow:0 0 0 3px rgba(111,220,184,.55)!important;}}
section[data-testid="stSidebar"] [data-baseweb="input"]:focus-within{{border-color:transparent!important;box-shadow:0 0 0 3px var(--mint)!important;}}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] [role="listbox"]{{background:#fff!important;}}
div[data-baseweb="popover"] li,div[data-baseweb="popover"] li *{{color:var(--ink)!important;}}
div[data-baseweb="popover"] li:hover{{background:var(--blue-soft)!important;}}
.stApp [data-testid="stTooltipIcon"] button[aria-label^="Help"]{{background:transparent!important;border:0!important;box-shadow:none!important;padding:0!important;}}
.stApp [data-testid="stTooltipIcon"] button[aria-label^="Help"] svg{{fill:none!important;color:var(--muted);}}
.stApp .stButton button,.stApp .stDownloadButton button{{background:#fff;color:var(--ink);border:1px solid var(--line);border-radius:12px;font-weight:600;transition:border-color .15s,box-shadow .15s,background .15s;}}
.stApp .stButton button:hover,.stApp .stDownloadButton button:hover{{border-color:var(--blue);color:var(--blue-deep);box-shadow:0 0 0 3px rgba(111,220,184,.45);}}
.stApp .stButton button:focus-visible,.stApp input:focus-visible{{outline:2px solid var(--blue);outline-offset:2px;}}
section[data-testid="stSidebar"] input:focus-visible{{outline:none;}}
div[data-testid="InputInstructions"]{{display:none!important;}}
@media (max-width:860px){{.rs-hero{{padding:28px 24px;gap:28px;}}.rs-hero h1{{font-size:2.1rem;}}}}
@media (prefers-reduced-motion:no-preference){{.rs-grid i{{animation:rs-in .5s ease both;}}}}
@keyframes rs-in{{from{{opacity:0;transform:scale(.5);}}to{{opacity:1;transform:none;}}}}
</style>"""


def brand() -> str:
    mark = "<span class='rs-mark'>" + "<i></i>" * 9 + "</span>"
    return (f"<div class='rs-brand'>{mark}<span class='rs-name'>RetireSim</span></div>"
            "<p class='rs-tag'>Test a retirement plan against thousands of possible futures.</p>")


def _initials(name: str) -> str:
    parts = [p for p in name.replace("_", " ").replace(".", " ").split() if p]
    return html.escape(("".join(p[0] for p in parts[:2]) or "?").upper())


def topbar(display_name: str | None) -> str:
    """Page header: a short title on the left, who is signed in on the right."""
    if display_name:
        chip = f"<span class='rs-chip'><span class='rs-av'>{_initials(display_name)}</span>{html.escape(display_name)}</span>"
    else:
        chip = "<span class='rs-chip guest'>Guest. Sign in from the sidebar to keep plans.</span>"
    return f"<div class='rs-top'><span class='t'>Retirement plan simulator</span>{chip}</div>"


def signed_in_card(display_name: str, username: str) -> str:
    return (f"<div class='rs-side-user'><span class='rs-av'>{_initials(display_name)}</span>"
            f"<div><div class='n'>{html.escape(display_name)}</div>"
            f"<div class='s'>Signed in as {html.escape(username)}</div></div></div>")


def futures_grid(success_probability: float, cells: int = 100) -> tuple[str, int]:
    """Returns (html, number of cells that ran out). Cells that fail are scattered,
    not stacked, so the grid reads as separate futures rather than a bar."""
    failed = int(round((1.0 - success_probability) * cells))
    if 0 < (1.0 - success_probability) and failed == 0:
        failed = 1                      # never show a perfect grid for a non-perfect result
    rng = np.random.default_rng(7)
    bad = set(rng.choice(cells, size=failed, replace=False).tolist()) if failed else set()
    squares = "".join("<i class='x'></i>" if i in bad else "<i></i>" for i in range(cells))
    return f"<div class='rs-grid' role='img' aria-label='{cells - failed} of {cells} futures last'>{squares}</div>", failed


def hero(success_probability: float, years: int, n_paths: int) -> str:
    grid, failed = futures_grid(success_probability)
    label = outlook_label(success_probability)
    cls = {"Strong": "rs-strong", "Moderate": "rs-moderate"}.get(label, "rs-risk")
    lasts = 100 - failed
    left = (f"<div><span class='rs-badge {cls}'><b></b>{label}</span>"
            f"<h1>The money lasts {years} years in {lasts} of 100 futures.</h1>"
            f"<p>{html.escape(outlook_detail(success_probability))}</p>"
            f"<p>Based on {n_paths:,} simulated markets, shown here as 100 sample futures.</p></div>")
    right = (f"<div>{grid}<div class='rs-key'><span><i></i>Money lasts</span>"
             "<span><i class='x'></i>Runs out</span></div></div>")
    return f"<div class='rs-hero'>{left}{right}</div>"


def stat_strip(items) -> str:
    """items: list of (label, value, note)."""
    cells = "".join(
        f"<div class='rs-stat'><div class='l'>{html.escape(l)}</div>"
        f"<div class='v'>{html.escape(v)}</div><div class='n'>{html.escape(n)}</div></div>"
        for l, v, n in items)
    return f"<div class='rs-strip'>{cells}</div>"


def note(text: str, kind: str = "info") -> str:
    return f"<div class='rs-note {kind}'>{html.escape(text)}</div>"


def heading(title: str, sub: str = "") -> str:
    s = f"<p class='rs-sub'>{html.escape(sub)}</p>" if sub else ""
    return f"<div class='rs-h'>{html.escape(title)}</div>{s}"


def key_numbers(stats, plan) -> list[tuple[str, str, str]]:
    lo, hi = stats.success_interval
    return [
        ("Chance it lasts", f"{stats.success_probability * 100:.0f}%",
         f"95% range {lo * 100:.0f}% to {hi * 100:.0f}%"),
        ("Typical ending balance", format_currency(stats.ending_real_percentiles[50]),
         "median, today's dollars"),
        ("Bad-luck ending balance", format_currency(stats.ending_real_percentiles[10]),
         "10th percentile, today's dollars"),
        ("First-year withdrawal rate", f"{plan.initial_withdrawal_rate * 100:.1f}%",
         f"{format_currency(plan.annual_spending)} of {format_currency(plan.starting_balance)}"),
    ]


def field_error(message: str) -> str:
    import html
    return f"<div class='rs-field-error'>{html.escape(message)}</div>"


def live_format_html() -> str:
    """A tiny script that adds commas to the number boxes as you type.
    It only touches boxes whose key ends in __text (the app's number fields)."""
    from pathlib import Path
    script = (Path(__file__).with_name("live_format.js")).read_text(encoding="utf-8")
    return f"<script>{script}</script>"

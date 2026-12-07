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
    "page": "#f3f6f8", "surface": "#ffffff", "ink": "#14212e", "ink2": "#4a5a68",
    "muted": "#7a8793", "line": "#dde3e8", "blue": "#2a78d6", "blue_deep": "#184f95",
    "blue_soft": "#e8f1fc", "good": "#0ca30c", "warn": "#fab219", "bad": "#d03b3b",
}


def css() -> str:
    t = TOKENS
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700;800&display=swap');
:root{{--page:{t['page']};--surface:{t['surface']};--ink:{t['ink']};--ink2:{t['ink2']};--muted:{t['muted']};
--line:{t['line']};--blue:{t['blue']};--blue-deep:{t['blue_deep']};--blue-soft:{t['blue_soft']};
--good:{t['good']};--warn:{t['warn']};--bad:{t['bad']};}}
html,body,[class*="css"],.stApp,.stMarkdown,button,input,textarea,select{{font-family:'Schibsted Grotesk',system-ui,-apple-system,'Segoe UI',sans-serif!important;}}
.stApp{{background:var(--page);color:var(--ink);}}
header[data-testid="stHeader"]{{background:transparent;}}
#MainMenu,footer{{visibility:hidden;}}
.block-container{{padding-top:2rem;padding-bottom:4rem;max-width:1180px;}}
section[data-testid="stSidebar"]{{background:var(--surface);border-right:1px solid var(--line);}}
section[data-testid="stSidebar"] .block-container{{padding-top:1.2rem;}}
section[data-testid="stSidebar"] h2,section[data-testid="stSidebar"] h3{{font-size:.95rem;font-weight:700;margin:1.1rem 0 .2rem;color:var(--ink);}}
.rs-brand{{display:flex;align-items:center;gap:.6rem;margin:0 0 .4rem;}}
.rs-mark{{width:26px;height:26px;border-radius:7px;background:var(--blue);display:grid;grid-template-columns:repeat(3,1fr);gap:2px;padding:5px;box-sizing:border-box;}}
.rs-mark i{{background:#fff;border-radius:1px;opacity:.95;display:block;}}
.rs-mark i:nth-child(2n){{opacity:.55;}}
.rs-name{{font-weight:800;font-size:1.2rem;letter-spacing:-.02em;color:var(--ink);}}
.rs-tag{{color:var(--ink2);font-size:.88rem;margin:0 0 .8rem;}}
.rs-hero{{background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:30px 34px;display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:36px;align-items:center;}}
.rs-hero h1{{font-size:2.35rem;line-height:1.1;font-weight:800;letter-spacing:-.03em;margin:0 0 .7rem;color:var(--ink);padding:0;}}
.rs-hero p{{margin:.3rem 0;color:var(--ink2);font-size:1.02rem;line-height:1.5;max-width:46ch;}}
.rs-badge{{display:inline-flex;align-items:center;gap:.45rem;font-weight:700;font-size:.9rem;border-radius:999px;padding:.28rem .8rem .28rem .6rem;margin-bottom:.9rem;}}
.rs-badge b{{width:.6rem;height:.6rem;border-radius:50%;display:inline-block;}}
.rs-strong{{background:#e6f5e6;color:#0a5a0a;}}.rs-strong b{{background:var(--good);}}
.rs-moderate{{background:#fff3d6;color:#7a5200;}}.rs-moderate b{{background:var(--warn);}}
.rs-risk{{background:#fbe4e4;color:#8f2222;}}.rs-risk b{{background:var(--bad);}}
.rs-grid{{display:grid;grid-template-columns:repeat(10,1fr);gap:5px;}}
.rs-grid i{{aspect-ratio:1;border-radius:4px;background:var(--blue);display:block;}}
.rs-grid i.x{{background:var(--bad);}}
.rs-key{{display:flex;gap:1.1rem;margin-top:.8rem;font-size:.84rem;color:var(--ink2);}}
.rs-key span{{display:inline-flex;align-items:center;gap:.4rem;}}
.rs-key i{{width:.75rem;height:.75rem;border-radius:3px;background:var(--blue);display:inline-block;}}
.rs-key i.x{{background:var(--bad);}}
.rs-strip{{display:grid;grid-template-columns:repeat(4,1fr);margin:1rem 0 1.4rem;background:var(--surface);border:1px solid var(--line);border-radius:18px;}}
.rs-stat{{padding:18px 24px;border-left:1px solid var(--line);}}
.rs-stat:first-child{{border-left:0;}}
.rs-stat .l{{color:var(--ink2);font-size:.86rem;margin-bottom:.25rem;}}
.rs-stat .v{{font-size:1.7rem;font-weight:700;letter-spacing:-.02em;color:var(--ink);}}
.rs-stat .n{{color:var(--muted);font-size:.8rem;margin-top:.15rem;}}
.rs-note{{border-radius:12px;padding:.8rem 1rem;font-size:.92rem;margin:.6rem 0;line-height:1.45;}}
.rs-note.info{{background:var(--blue-soft);color:var(--blue-deep);}}
.rs-note.warn{{background:#fff3d6;color:#6b4800;}}
.rs-note.bad{{background:#fbe4e4;color:#7d1d1d;}}
.rs-h{{font-size:1.25rem;font-weight:700;letter-spacing:-.015em;margin:1.4rem 0 .2rem;color:var(--ink);}}
.rs-sub{{color:var(--ink2);font-size:.95rem;margin:0 0 .8rem;max-width:70ch;}}
.rs-panel{{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:18px 20px;margin:.5rem 0 1rem;}}
div[data-testid="stRadio"] [role="radiogroup"][aria-orientation="horizontal"]{{gap:.35rem;flex-wrap:wrap;}}
div[data-testid="stTabs"] [data-baseweb="tab-list"]{{gap:.3rem;border-bottom:1px solid var(--line);}}
div[data-testid="stTabs"] [data-baseweb="tab"]{{height:44px;padding:0 14px;font-weight:600;color:var(--ink2);}}
div[data-testid="stTabs"] [aria-selected="true"]{{color:var(--blue-deep);}}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"]{{background:var(--blue);height:3px;}}
div[data-testid="stFormSubmitButton"] button,.stDownloadButton button{{border-radius:10px;font-weight:700;}}
div[data-testid="stFormSubmitButton"] button{{background:var(--blue);color:#fff;border:0;width:100%;padding:.6rem 0;}}
div[data-testid="stFormSubmitButton"] button:hover{{background:var(--blue-deep);color:#fff;}}
div[data-testid="stMetric"]{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 16px;}}
div[data-testid="stExpander"]{{border:1px solid var(--line);border-radius:12px;background:var(--surface);}}
:root{{color-scheme:light;}}
:where(.stApp) :where(p,li,span,label){{color:var(--ink);}}.stApp{{color:var(--ink);}}
.stApp [data-testid="stWidgetLabel"] p,.stApp label p,.stApp [data-testid="stCaptionContainer"] *{{color:var(--ink2)!important;}}
.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],.stApp [data-baseweb="select"]>div,.stApp textarea{{background:#fff!important;border-color:var(--line)!important;border-radius:10px!important;}}
.stApp input,.stApp textarea{{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;caret-color:var(--blue);}}
.stApp [data-baseweb="select"] *{{color:var(--ink)!important;}}
.stApp [data-baseweb="input"]:focus-within,.stApp [data-baseweb="select"]>div:focus-within{{border-color:var(--blue)!important;box-shadow:0 0 0 3px var(--blue-soft)!important;}}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] [role="listbox"]{{background:#fff!important;}}
div[data-baseweb="popover"] li,div[data-baseweb="popover"] li *{{color:var(--ink)!important;}}
div[data-baseweb="popover"] li:hover{{background:var(--blue-soft)!important;}}
.stApp [data-testid="stNumberInput"] button{{background:var(--page)!important;color:var(--ink)!important;border-color:var(--line)!important;}}
.stApp [data-testid="stNumberInput"] button svg{{fill:var(--ink)!important;}}
.stApp [data-testid="stExpander"] summary,.stApp [data-testid="stExpander"] summary *{{color:var(--ink)!important;font-weight:600;}}
.stApp .stButton button,.stApp .stDownloadButton button{{background:#fff;color:var(--ink);border:1px solid var(--line);border-radius:10px;font-weight:600;transition:border-color .15s,box-shadow .15s;}}
.stApp .stButton button:hover,.stApp .stDownloadButton button:hover{{border-color:var(--blue);color:var(--blue-deep);box-shadow:0 0 0 3px var(--blue-soft);}}
.stApp .stButton button:focus-visible,.stApp input:focus-visible{{outline:2px solid var(--blue);outline-offset:2px;}}
.rs-hero,.rs-strip,.rs-panel,div[data-testid="stExpander"]{{box-shadow:0 1px 2px rgba(20,33,46,.04),0 8px 24px rgba(20,33,46,.05);}}
.rs-hero{{background:linear-gradient(135deg,#fff 0%,#f4f8fe 100%);}}
div[data-testid="stTabs"] [data-baseweb="tab"]{{border-radius:10px 10px 0 0;}}
div[data-testid="stTabs"] [aria-selected="true"]{{background:var(--blue-soft);}}
div[data-testid="stFormSubmitButton"] button,div[data-testid="stFormSubmitButton"] button *{{color:#fff!important;}}
div[data-testid="InputInstructions"]{{display:none!important;}}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{{gap:.7rem;}}
section[data-testid="stSidebar"] [data-testid="stForm"]{{border:0!important;padding:0!important;}}
[data-testid="stSidebarContent"]{{overscroll-behavior:contain;scrollbar-width:thin;}}
section[data-testid="stSidebar"] [data-testid="stExpander"] details{{border-radius:12px;}}
section[data-testid="stSidebar"] [data-testid="stExpanderDetails"]{{padding-top:.2rem;}}
[class*="st-key-FormSubmitter-plan_form"]{{position:sticky;bottom:0;z-index:5;width:100%;background:linear-gradient(rgba(255,255,255,0),#fff 40%);padding:1.4rem 0 .7rem;}}
[class*="st-key-FormSubmitter-plan_form"] [data-testid="stFormSubmitButton"],[class*="st-key-FormSubmitter-plan_form"] button{{width:100%;}}
[data-testid="stTabs"]>div:first-child{{position:sticky;top:0;z-index:20;background:var(--page);box-shadow:0 1px 0 #dde3e8;}}
.rs-top{{display:flex;justify-content:space-between;align-items:center;gap:1rem;margin:0 0 1.1rem;}}
.rs-top .t{{color:var(--ink2);font-size:.95rem;font-weight:500;}}
.rs-chip{{display:inline-flex;align-items:center;gap:.55rem;background:var(--surface);border:1px solid var(--line);border-radius:999px;padding:.3rem .9rem .3rem .35rem;font-size:.88rem;font-weight:600;color:var(--ink);}}
.rs-chip.guest{{padding:.3rem .9rem;color:var(--ink2);font-weight:500;}}
.rs-av{{width:26px;height:26px;border-radius:50%;background:var(--blue);color:#fff;display:inline-grid;place-items:center;font-size:.78rem;font-weight:700;}}
.rs-side-user{{display:flex;align-items:center;gap:.6rem;background:var(--blue-soft);border-radius:12px;padding:.6rem .8rem;margin:.2rem 0 .5rem;}}
.rs-side-user .n{{font-weight:700;color:var(--blue-deep);line-height:1.15;}}
.rs-side-user .s{{font-size:.78rem;color:var(--ink2);}}
@media (max-width:860px){{.rs-hero{{grid-template-columns:1fr;padding:22px;}}.rs-strip{{grid-template-columns:repeat(2,1fr);}}.rs-stat:nth-child(3){{border-left:0;}}.rs-hero h1{{font-size:1.8rem;}}}}
@media (prefers-reduced-motion:no-preference){{.rs-grid i{{animation:rs-in .5s ease both;}}}}
@keyframes rs-in{{from{{opacity:0;transform:scale(.6);}}to{{opacity:1;transform:none;}}}}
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

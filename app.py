"""
AI Research Paper Finder - Streamlit app
UI redesigned to match the supplied mockup (sage / cream / burgundy).
Requires: streamlit >= 1.39  (container keys, popover, tertiary buttons)
Backend logic (FAISS + ChromaDB search) is unchanged.
"""
import base64
import html
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Make the existing src modules importable from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from data_loader import load_data
from preprocessing import preprocess_data
from faiss_search import build_faiss_index, search_papers
from chroma_search import search_chroma
from sentence_transformers import SentenceTransformer
import chromadb

RESULT_LIMIT = 25          # results fetched per engine (5 pages of 5)
PAGE_SIZE = 5              # results shown per page
USER_INITIALS = "JD"       # shown in the avatar circle
POPULAR = ["Deep Learning", "Computer Vision", "NLP", "Machine Learning"]
POPULAR_QUERY = {"NLP": "Natural Language Processing"}

st.set_page_config(
    page_title="AI Research Paper Finder",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
THEMES = {
    "light": dict(bg="#f3ece0", card="#fffaf1", ink="#25251f", muted="#5f5e55",
                  line="#e0d6c6", bar="#4a4e43", side="#ece5d8", chip="#e4e2d6"),
    "dark": dict(bg="#1c1e19", card="#2b2e26", ink="#efe9dc", muted="#b4b1a4",
                 line="#3b3e35", bar="#2f332b", side="#23261f", chip="#3a3e34"),
}

STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stMarkdown, button, input, label, textarea { font-family:'Inter',sans-serif; }
.stApp { background:var(--bg); color:var(--ink); }
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stSidebar"],
[data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stToolbar"], [data-testid="stDecoration"] { display:none !important; }
.block-container { max-width:1240px; padding:1.2rem 1.4rem 2.5rem; }
h1,h2,h3,.serif { font-family:'Playfair Display',Georgia,serif; color:var(--ink); letter-spacing:-.01em; }
[data-testid="stMarkdownContainer"], .stCheckbox label, .stSlider label, .stRadio label,
.stSelectbox label, .stCaption, [data-testid="stCaptionContainer"] { color:var(--ink); }
[data-testid="stVerticalBlock"] { gap:.8rem; }
[data-testid="stForm"] { border:0 !important; padding:0 !important; }

/* inputs */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
  background:var(--card) !important; border-radius:999px !important; border-color:var(--line) !important; }
div[data-testid="stTextInput"] input { color:var(--ink) !important; padding-left:2.5rem;
  background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='%2377766d' stroke-width='2' stroke-linecap='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='M20 20l-4-4'/%3E%3C/svg%3E") no-repeat 14px center; }
[data-baseweb="select"] div { color:var(--ink) !important; }

[data-testid="InputInstructions"] { display:none !important; }
[data-testid="stTextInputRootElement"] { background:var(--card) !important; border:1px solid var(--line) !important; border-radius:999px !important; }
[data-testid="stTextInputRootElement"]:focus-within { border-color:var(--burg) !important; box-shadow:none !important; }
.st-key-hero_search [data-testid="stTextInputRootElement"], .st-key-hero_search [data-testid="stTextInputRootElement"]:focus-within {
  background:transparent !important; border:0 !important; box-shadow:none !important; }

/* buttons */
.stButton > button, .stFormSubmitButton > button, .stLinkButton > a, [data-testid="stPopover"] > div > button {
  border-radius:10px; font-weight:600; min-height:2.4rem; box-shadow:none; }
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"], .stLinkButton > a[kind="primary"] {
  background:var(--burg) !important; border:1px solid var(--burg) !important; color:#fff8ed !important; }
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background:var(--burg-d) !important; border-color:var(--burg-d) !important; }
button[data-testid="stBaseButton-secondary"], button[data-testid="stBaseButton-secondaryFormSubmit"] {
  background:var(--card) !important; border:1px solid var(--line) !important; color:var(--ink) !important; }
button[data-testid="stBaseButton-tertiary"] { color:var(--ink) !important; background:transparent !important; border:0 !important; }
button p, button [data-testid="stMarkdownContainer"], a[data-testid^="stBaseLinkButton"] p,
a[data-testid^="stBaseLinkButton"] [data-testid="stMarkdownContainer"] { color:inherit !important; }
a[data-testid="stBaseLinkButton-primary"] { background:var(--burg) !important; border:1px solid var(--burg) !important; color:#fff8ed !important; border-radius:10px; }
div[role="slider"] { background:var(--burg) !important; }
div[data-testid="stSliderThumbValue"], div[data-testid="stSliderTickBarMin"], div[data-testid="stSliderTickBarMax"] { color:var(--ink) !important; }

/* top bar */
.st-key-topbar { background:var(--bar); border-radius:16px; padding:.5rem 1.4rem; min-height:72px; justify-content:center; }
.st-key-topbar [data-testid="stMarkdownContainer"], .st-key-topbar [data-testid="stMarkdownContainer"] p { margin:0 !important; }
.st-key-topbar [data-testid="stElementContainer"] { margin:0; }
.st-key-topbar [data-testid="stHorizontalBlock"] { align-items:center; gap:.4rem; }
.st-key-topbar button, .st-key-topbar [data-testid="stPopover"] > div > button {
  background:transparent !important; border:0 !important; color:#efe9dc !important; font-weight:500;
  font-size:.85rem; min-height:2rem; }
.st-key-topbar button:hover { background:rgba(255,255,255,.1) !important; color:#fff !important; }
.st-key-topbar [data-testid="stPopover"] > div > button { border:1px solid rgba(255,255,255,.55) !important; border-radius:999px; padding:0 1rem; }
.brand { display:flex; align-items:center; gap:12px; font-family:'Playfair Display',Georgia,serif;
  font-weight:700; font-size:1.2rem; color:#f5efe3; }
.avatar { width:38px; height:38px; border-radius:50%; background:#efe7d6; color:var(--burg-d);
  display:grid; place-items:center; font-weight:700; font-size:.85rem; margin-left:auto; }

/* hero */
.st-key-hero { background:radial-gradient(circle at 78% 30%, rgba(230,224,208,.16), transparent 34%),
  linear-gradient(120deg,#4a4e43 0%,#666a5d 55%,#8a8b7c 100%);
  border-radius:0; padding:3rem 3rem 6.5rem; position:relative; overflow:hidden; min-height:470px; margin-top:-.8rem; }
.st-key-hero::after { content:""; position:absolute; left:0; right:0; bottom:-80px; height:160px;
  background:var(--bg); border-radius:50%; z-index:1; }
.st-key-hero > div { position:relative; z-index:2; }
.hero-title { font-family:'Playfair Display',Georgia,serif; font-size:3rem; line-height:1.12; color:#fff8ed; font-weight:600; max-width:560px; }
.hero-sub { color:#efe8da; font-size:1.05rem; line-height:1.55; max-width:430px; margin-top:.4rem; }
.hero-label { color:#efe8da; font-size:.82rem; display:flex; align-items:center; min-height:1.75rem; }
.st-key-hero_search [data-testid="stForm"] { background:var(--card); border-radius:999px; padding:.32rem .35rem .32rem .25rem !important;
  box-shadow:0 8px 24px rgba(0,0,0,.2); max-width:600px; }
.st-key-hero_search [data-baseweb="input"], .st-key-hero_search [data-baseweb="base-input"] { background:transparent !important; border:0 !important; }
.st-key-hero_search input { background-color:transparent !important; }
.st-key-hero_search button { border-radius:999px; min-height:2.6rem; }
.st-key-hero_search [data-testid="stHorizontalBlock"], .st-key-chips [data-testid="stHorizontalBlock"] { align-items:center; gap:.5rem; }
.st-key-chips button { background:transparent !important; border:1px solid rgba(255,255,255,.55) !important; color:#f4eee2 !important;
  border-radius:999px; min-height:1.75rem; font-size:.72rem; padding:0 .75rem; font-weight:500; }
.st-key-chips button:hover { background:rgba(255,255,255,.12) !important; }
.features { display:flex; gap:2.5rem; padding:.2rem 1rem; flex-wrap:wrap; }
.feature { display:flex; align-items:center; gap:.9rem; }
.feature-icon { width:46px; height:46px; border-radius:50%; background:var(--chip); display:grid; place-items:center; }
.feature b { display:block; font-size:.88rem; color:var(--ink); }
.feature span { font-size:.76rem; color:var(--muted); }

/* filters */
.st-key-filters { background:var(--side); border-radius:14px; padding:1.2rem 1.1rem; }
.f-title { font-family:'Playfair Display',Georgia,serif; font-size:1.25rem; font-weight:700; margin-bottom:.2rem; }
.f-label { font-weight:600; font-size:.88rem; margin:.3rem 0 .1rem; }
.st-key-filters .stCheckbox label p { font-size:.82rem; }
.st-key-filters [data-testid="stVerticalBlock"] { gap:.45rem; }
.st-key-clear_filters button { background:transparent !important; border:0 !important; font-weight:500; width:100%; }

/* result tabs / sort */
.sort-label { text-align:right; font-size:.85rem; padding-top:.5rem; color:var(--ink); }

/* paper cards */
[class*="st-key-card_"], .st-key-detail, .st-key-related, .st-key-metric_a, .st-key-metric_b, .st-key-metric_c, .st-key-metric_chart, .st-key-metric_donut {
  background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem;
  box-shadow:0 3px 10px rgba(52,44,33,.05); }
[class*="st-key-card_"] [data-testid="stHorizontalBlock"] { align-items:center; }
.thumb { width:62px; height:82px; background:#fff; border:1px solid var(--line); border-radius:4px; padding:11px 8px; }
.thumb i { display:block; height:100%; background-image:repeating-linear-gradient(to bottom,#bdb8aa 0,#bdb8aa 2px,transparent 2px,transparent 7px); opacity:.8; }
.thumb-lg { width:100%; aspect-ratio:3/4; background:#fff; border:1px solid var(--line); border-radius:4px; padding:34px 22px; position:relative; }
.thumb-lg i { display:block; height:100%; background-image:repeating-linear-gradient(to bottom,#9d988b 0,#9d988b 3px,transparent 3px,transparent 14px); opacity:.7; }
.src-badge { position:absolute; left:0; bottom:0; background:var(--burg); color:#fff8ed; font-size:.8rem; padding:.3rem .9rem; }
.p-title { font-weight:700; font-size:1rem; line-height:1.35; color:var(--ink); }
.p-meta { color:var(--muted); font-size:.78rem; margin:.35rem 0 .45rem; }
.p-abs { color:var(--muted); font-size:.84rem; line-height:1.5; }
.score { margin-bottom:.55rem; background:var(--chip); color:var(--ink); border-radius:999px; padding:.45rem .9rem; font-weight:700; text-align:center; font-size:.92rem; line-height:1.15; }
.score small { display:block; font-weight:400; font-size:.66rem; }
.src { display:inline-block; border-radius:999px; padding:1px 10px; font-size:.68rem; font-weight:600; vertical-align:middle; }
.src.both { background:var(--burg); color:#fff8ed; }
.src.faiss { background:#dfe3d8; color:#25251f; }
.src.chroma { background:#e6d9c4; color:#25251f; }
.score-lg { background:var(--burg); color:#fff8ed; border-radius:10px; padding:.55rem 1rem; text-align:center; font-weight:700; font-size:1.05rem; line-height:1.2; width:fit-content; margin-left:auto; }
.score-lg small { display:block; font-weight:500; font-size:.78rem; }
[class*="st-key-card_"] button { min-height:2rem; font-size:.74rem; }
.st-key-pager button { min-height:1.9rem; min-width:1.9rem; padding:0 .35rem; font-size:.8rem; border-radius:6px; }

/* detail */
.d-title { font-family:'Playfair Display',Georgia,serif; font-size:2rem; line-height:1.22; font-weight:700; color:var(--ink); }
.d-meta { display:flex; gap:1.6rem; flex-wrap:wrap; color:var(--ink); font-size:.82rem; margin:1rem 0 1.2rem; }
.d-meta span { display:flex; align-items:center; gap:.45rem; }
.d-abs { line-height:1.7; font-size:.92rem; color:var(--ink); opacity:.9; margin-bottom:1rem; }
.st-key-back button { background:transparent !important; border:0 !important; font-size:.85rem; padding:0; justify-content:flex-start; }
.rel-row { display:flex; align-items:center; gap:.7rem; min-height:50px; }
.thumb-sm { flex:0 0 34px; width:34px; height:46px; background:#fff; border:1px solid var(--line); border-radius:3px; padding:7px 5px; }
.thumb-sm i { display:block; height:100%; background-image:repeating-linear-gradient(to bottom,#bdb8aa 0,#bdb8aa 2px,transparent 2px,transparent 6px); opacity:.8; }
.rel-title { font-size:.8rem; line-height:1.35; color:var(--ink); }
.st-key-related [data-testid="stHorizontalBlock"] { align-items:center; }
.st-key-related button { min-height:2rem; font-size:1.2rem; }

/* analytics */
.st-key-analytics_nav { background:var(--side); border-radius:12px; padding:.7rem; }
.st-key-analytics_nav [data-testid="stVerticalBlock"] { gap:.25rem; }
.st-key-analytics_nav button { width:100%; justify-content:flex-start; border-radius:8px; min-height:2.7rem; padding:0 .9rem; }
.metric { display:flex; align-items:center; gap:.9rem; }
.metric .feature-icon { background:transparent; }
.metric b { font-size:1.45rem; font-family:'Playfair Display',Georgia,serif; display:block; line-height:1.1; }
.metric span { color:var(--muted); font-size:.78rem; }
.panel-title { font-weight:700; font-size:1rem; margin-bottom:.6rem; }
.legend { display:flex; flex-direction:column; gap:.55rem; font-size:.78rem; }
.legend div { display:flex; align-items:center; gap:.5rem; }
.legend i { width:9px; height:9px; border-radius:50%; display:inline-block; }
.legend em { margin-left:auto; font-style:normal; padding-left:1rem; }
.st-key-footer_band { background:linear-gradient(100deg,#3f4339,#6d7064); border-radius:14px; padding:1.1rem 1.5rem; margin-top:1rem; }
.st-key-footer_band [data-testid="stHorizontalBlock"] { align-items:center; }
.fb-title { font-family:'Playfair Display',Georgia,serif; color:#fff5e8; font-size:1.05rem; font-weight:600; }
.fb-sub { color:#e5dccd; font-size:.78rem; }
.fb-wrap { display:flex; align-items:center; gap:1rem; }
"""


def theme_vars():
    t = THEMES["dark" if st.session_state.get("dark") else "light"]
    body = ";".join(f"--{k}:{v}" for k, v in t.items())
    return f":root{{{body};--burg:#641f2a;--burg-d:#4b1720}}"


# ---------------------------------------------------------------------------
# Inline icons
# ---------------------------------------------------------------------------
def _svg(path, size=20, color="currentColor", sw=1.7):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{path}</svg>')


BOOK_PATH = '<path d="M12 6c-2-1.5-5-2-9-2v14c4 0 7 .5 9 2 2-1.5 5-2 9-2V4c-4 0-7 .5-9 2z"/><path d="M12 6v14"/>'
ICONS = {
    "book": BOOK_PATH,
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    "folder": '<path d="M3 6a2 2 0 0 1 2-2h4l2 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "dual": '<path d="M3 6a2 2 0 0 1 2-2h4l2 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><circle cx="12" cy="14" r="3"/>',
    "gear": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M9 12l2 2 4-4"/>',
    "doc": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 12h6M9 16h6"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
    "bolt": '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>',
}


def icon(name, size=20, color="currentColor"):
    return _svg(ICONS[name], size, color)


def _hero_svg():
    return """<svg viewBox="0 0 540 340" xmlns="http://www.w3.org/2000/svg">
<g stroke="#e9e2d0" stroke-opacity=".28" fill="#e9e2d0">
<line x1="20" y1="60" x2="120" y2="30"/><line x1="120" y1="30" x2="210" y2="90"/><line x1="210" y1="90" x2="150" y2="170"/>
<line x1="150" y1="170" x2="60" y2="130"/><line x1="60" y1="130" x2="20" y2="60"/><line x1="210" y1="90" x2="320" y2="60"/>
<line x1="150" y1="170" x2="260" y2="210"/><line x1="320" y1="60" x2="400" y2="110"/>
<circle cx="20" cy="60" r="4" fill-opacity=".6"/><circle cx="120" cy="30" r="4" fill-opacity=".6"/><circle cx="210" cy="90" r="5" fill-opacity=".6"/>
<circle cx="150" cy="170" r="4" fill-opacity=".6"/><circle cx="60" cy="130" r="3" fill-opacity=".6"/><circle cx="320" cy="60" r="4" fill-opacity=".6"/>
<circle cx="260" cy="210" r="3" fill-opacity=".6"/><circle cx="400" cy="110" r="3" fill-opacity=".6"/></g>
<rect x="215" y="262" width="300" height="46" rx="4" fill="#4a2a2c"/><rect x="225" y="270" width="285" height="30" fill="#e8dcc4"/>
<rect x="240" y="222" width="262" height="40" rx="4" fill="#2f3b33"/><rect x="250" y="230" width="248" height="24" fill="#d9cfb8"/>
<rect x="228" y="184" width="272" height="38" rx="4" fill="#6a2430"/><rect x="238" y="191" width="256" height="24" fill="#e8dcc4"/>
<path d="M300 150 q70 22 140 0 v26 q-70 20 -140 0z" fill="#1d211e"/>
<polygon points="260,138 370,98 480,138 370,176" fill="#252a26"/><polygon points="370,98 480,138 370,176 370,150" fill="#1d211e"/>
<path d="M370 138 L452 150 L456 196" stroke="#a88f5f" stroke-width="3" fill="none"/><rect x="450" y="194" width="12" height="22" rx="3" fill="#a88f5f"/>
</svg>"""


def hero_art_css():
    """Hero illustration. Drop a PNG at assets/hero.png to use your own photo instead."""
    custom = PROJECT_ROOT / "assets" / "hero.png"
    if custom.exists():
        uri = "data:image/png;base64," + base64.b64encode(custom.read_bytes()).decode()
    else:
        uri = "data:image/svg+xml;base64," + base64.b64encode(_hero_svg().encode()).decode()
    return (".st-key-hero::before{content:'';position:absolute;inset:0;z-index:0;"
            f"background:url({uri}) no-repeat right 4% bottom 95px / min(46%,540px) auto;}}")


# ---------------------------------------------------------------------------
# Load project resources once
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading your research database and search models...")
def load_project_resources():
    papers = load_data()
    papers = preprocess_data(papers).reset_index(drop=True)

    embedding_path = PROJECT_ROOT / "embeddings" / "paper_embeddings.npy"
    if not embedding_path.exists():
        raise FileNotFoundError("Embeddings file not found. Run: python src/embedding_model.py")

    embeddings = np.load(embedding_path).astype("float32")
    faiss_index = build_faiss_index(embeddings)
    model = SentenceTransformer("all-MiniLM-L6-v2")

    client = chromadb.PersistentClient(path=str(PROJECT_ROOT / "chroma_db"))
    collection = client.get_collection(name="research_papers")
    return papers, model, faiss_index, collection


# ---------------------------------------------------------------------------
# Session state + theme injection
# ---------------------------------------------------------------------------
defaults = {
    "page": "Home",
    "query": "",
    "search_input": "",
    "faiss_results": [],
    "chroma_results": [],
    "search_time": None,
    "selected_paper": None,
    "history": [],
    "last_overlap": None,
    "combined_results": [],
    "dark": False,
    "page_num": 1,
    "result_tab": "FAISS Results",
    "sort_by": "Relevance",
    "analytics_section": "Analytics",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

def dynamic_css():
    page_now = st.session_state.page
    css = ""
    active_nav = {"Home": "home", "Search": "search", "About": "about", "Analytics": "analytics"}.get(page_now)
    if active_nav:
        css += f".st-key-nav_{active_nav} button{{border-bottom:2px solid #efe9dc !important;border-radius:0 !important;}}"
    if page_now == "Home":
        css += ".st-key-topbar{border-radius:16px 16px 0 0 !important;}" + hero_art_css()
    if (st.get_option("theme.primaryColor") or "").lower() != "#641f2a":
        css += '[data-testid="stSlider"] div[style*="linear-gradient"]{filter:saturate(.8) brightness(.6);}'
    return css


st.markdown(f"<style>{theme_vars()}{STATIC_CSS}{dynamic_css()}</style>", unsafe_allow_html=True)

try:
    papers, model, faiss_index, chroma_collection = load_project_resources()
except Exception as error:
    st.error(f"Unable to load the project resources: {error}")
    st.info("Check that the dataset, embeddings, and ChromaDB collection exist. "
            "The project setup scripts should be run before starting this app.")
    st.stop()

category_counts = papers["category"].fillna("Uncategorized").astype(str).value_counts()
TOP_CATEGORIES = category_counts.head(4).index.tolist()
OTHER_CATEGORIES = category_counts.index[4:].tolist()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
esc = html.escape


def get_year_range(df):
    years = pd.to_numeric(df["year"], errors="coerce").dropna()
    if years.empty:
        return 2000, 2026
    lo, hi = int(years.min()), int(years.max())
    return (lo, hi) if lo < hi else (lo, lo + 1)


def go(page_name):
    st.session_state.page = page_name


def toggle_theme():
    st.session_state.dark = not st.session_state.dark


def set_page_num(n):
    st.session_state.page_num = n


def reset_page_num():
    st.session_state.page_num = 1


def set_section(name):
    st.session_state.analytics_section = name


def open_paper(paper):
    st.session_state.selected_paper = paper
    st.session_state.page = "Paper details"


RRF_K = 60


def combine_results(faiss_results, chroma_results, limit=RESULT_LIMIT):
    """Merge FAISS and ChromaDB lists with Reciprocal Rank Fusion.
    RRF(p) = 1/(60 + rank_faiss) + 1/(60 + rank_chroma); a missing engine adds 0.
    Raw scores are never mixed: similarity (higher=better) and distance (lower=better)
    are not comparable, so only ranks are used."""
    merged = {}
    for engine, results in (("FAISS", faiss_results), ("ChromaDB", chroma_results)):
        for rank, item in enumerate(results, start=1):
            key = str(item.get("title", "")).strip().lower()
            entry = merged.setdefault(key, {"paper": dict(item), "faiss_rank": None, "chroma_rank": None})
            if engine == "FAISS":
                entry["faiss_rank"] = rank
                entry["paper"].update(item)           # FAISS record is the base
            else:
                entry["chroma_rank"] = rank
                entry["paper"].setdefault("abstract", item.get("abstract", ""))
                entry["paper"]["distance"] = item.get("distance")
    best_possible = 2.0 / (RRF_K + 1)
    combined = []
    for entry in merged.values():
        rrf = sum(1.0 / (RRF_K + r) for r in (entry["faiss_rank"], entry["chroma_rank"]) if r)
        paper = entry["paper"]
        paper["rrf"] = rrf
        paper["relevance"] = rrf / best_possible          # 1.00 = rank 1 in both engines
        paper["faiss_rank"], paper["chroma_rank"] = entry["faiss_rank"], entry["chroma_rank"]
        paper["sources"] = ("FAISS + ChromaDB" if entry["faiss_rank"] and entry["chroma_rank"]
                            else "FAISS" if entry["faiss_rank"] else "ChromaDB")
        combined.append(paper)
    combined.sort(key=lambda p: p["rrf"], reverse=True)
    return combined[:limit]


def run_search(query):
    query = (query or "").strip()
    if not query:
        st.warning("Please enter a research topic to search.")
        return

    start = time.perf_counter()
    faiss_results = search_papers(query, faiss_index, model, papers, top_k=RESULT_LIMIT)
    chroma_response = search_chroma(query, chroma_collection, model, top_k=RESULT_LIMIT)
    elapsed = time.perf_counter() - start

    chroma_results = []
    documents = chroma_response.get("documents", [[]])[0]
    metadatas = chroma_response.get("metadatas", [[]])[0]
    distances = chroma_response.get("distances", [[]])[0]
    for document, metadata, distance in zip(documents, metadatas, distances):
        item = dict(metadata)
        item["abstract"] = document
        item["distance"] = float(distance)
        chroma_results.append(item)

    # Overlap@5: how many of the top-5 papers both engines agree on.
    f5 = {item["title"] for item in faiss_results[:5]}
    c5 = {item["title"] for item in chroma_results[:5]}
    overlap = len(f5 & c5) / max(1, min(5, len(faiss_results), len(chroma_results)))

    st.session_state.query = query
    # When searching from the Home page, carry the query
    # into the Search page's input field.
    if st.session_state.page == "Home":
        st.session_state.search_input = query
    st.session_state.faiss_results = faiss_results
    st.session_state.chroma_results = chroma_results
    st.session_state.combined_results = combine_results(faiss_results, chroma_results)
    st.session_state.search_time = elapsed
    st.session_state.last_overlap = overlap
    st.session_state.page_num = 1
    st.session_state.history.insert(0, {
        "query": query, "time": elapsed, "overlap": overlap,
        "timestamp": time.strftime("%d %b %Y, %H:%M"),
    })
    st.session_state.history = st.session_state.history[:20]
    st.session_state.page = "Search"


def apply_filters(results, year_values, selected_categories):
    filtered = []
    for item in results:
        year = pd.to_numeric(item.get("year"), errors="coerce")
        if pd.isna(year) or not (year_values[0] <= int(year) <= year_values[1]):
            continue
        if selected_categories and str(item.get("category", "")) not in selected_categories:
            continue
        filtered.append(item)
    return filtered


def apply_filter_action():
    """
    Apply filters using the current search input.
    If the search input is empty, browse the complete dataset
    instead of retaining results from the previous query.
    """
    current_query = str(
        st.session_state.get("search_input", "")
    ).strip()

    previous_query = str(
        st.session_state.get("query", "")
    ).strip()

    # If the user entered a new keyword but clicked
    # Apply Filters instead of Search, run the new query.
    if current_query:
        if current_query != previous_query:
            run_search(current_query)

        st.session_state.page_num = 1
        return

    # If the user cleared the search box,
    # remove the old keyword search results.
    st.session_state.query = ""

    # Load all papers from the dataset.
    st.session_state.combined_results = papers.to_dict(
        orient="records"
    )

    # These are not results from the two search engines.
    st.session_state.faiss_results = []
    st.session_state.chroma_results = []
    st.session_state.search_time = None
    st.session_state.last_overlap = None
    st.session_state.page_num = 1


def sort_results(items, mode):
    def year_of(p):
        y = pd.to_numeric(p.get("year"), errors="coerce")
        return 0 if pd.isna(y) else int(y)
    if mode == "Year (newest)":
        return sorted(items, key=year_of, reverse=True)
    if mode == "Year (oldest)":
        return sorted(items, key=year_of)
    if mode == "Title (A-Z)":
        return sorted(items, key=lambda p: str(p.get("title", "")).lower())
    return items


def clear_filters():
    lo, hi = get_year_range(papers)
    st.session_state["filter_year_range"] = (lo, hi)
    for c in TOP_CATEGORIES:
        st.session_state[f"cat_{c}"] = False
    st.session_state["cat_others"] = False
    st.session_state.page_num = 1


def source_badge(paper):
    label = paper.get("sources")
    if not label:
        return ""
    cls = {"FAISS + ChromaDB": "both", "FAISS": "faiss"}.get(label, "chroma")
    text = "Found by both" if label == "FAISS + ChromaDB" else label
    return f"<span class='src {cls}'>{text}</span>"


def score_pill(paper):
    if paper.get("relevance") is not None:
        return f"<div class='score'>{float(paper['relevance']):.2f}<small>Relevance</small></div>"
    if paper.get("similarity") is not None:
        return f"<div class='score'>{float(paper['similarity']):.4f}<small>Similarity</small></div>"
    if paper.get("distance") is not None:
        return f"<div class='score'>{float(paper['distance']):.4f}<small>Distance</small></div>"
    return ""


def thumb():
    return "<div class='thumb'><i></i></div>"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
def show_header():
    page = st.session_state.page
    brand = f"<div class='brand'>{icon('book', 34, '#f5efe3')}<span>AI Research Paper Finder</span></div>"
    avatar = f"<div class='avatar'>{esc(USER_INITIALS)}</div>"

    with st.container(key="topbar"):
        if page == "Home":
            c = st.columns([8, 0.95, 0.95, 1.1, 0.5])
            c[0].markdown(brand, unsafe_allow_html=True)
            c[1].button("Search", key="nav_search", on_click=go, args=("Search",), use_container_width=True)
            c[2].button("About", key="nav_about", on_click=go, args=("About",), use_container_width=True)
            c[3].button("Analytics", key="nav_analytics", on_click=go, args=("Analytics",), use_container_width=True)
            c[4].button(" ", key="theme_toggle", icon=":material/light_mode:", on_click=toggle_theme)
        elif page == "Search":
            c = st.columns([6.2, 0.9, 1.8, 0.5])
            c[0].markdown(brand, unsafe_allow_html=True)
            c[1].button("Home", key="nav_home", on_click=go, args=("Home",), use_container_width=True)
            with c[2].popover("Search History", icon=":material/history:", use_container_width=True):
                if not st.session_state.history:
                    st.caption("No searches yet.")
                for i, item in enumerate(st.session_state.history[:8]):
                    st.button(item["query"], key=f"hist_{i}", on_click=run_search,
                              args=(item["query"],), use_container_width=True)
            c[3].markdown(avatar, unsafe_allow_html=True)
        else:
            c = st.columns([6.1, 0.9, 0.9, 1.1, 0.5])
            c[0].markdown(brand, unsafe_allow_html=True)
            c[1].button("Home", key="nav_home", on_click=go, args=("Home",), use_container_width=True)
            c[2].button("Search", key="nav_search", on_click=go, args=("Search",), use_container_width=True)
            c[3].button("Analytics", key="nav_analytics", on_click=go, args=("Analytics",), use_container_width=True)
            c[4].markdown(avatar, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Search page pieces
# ---------------------------------------------------------------------------
def render_filters():
    min_year, max_year = get_year_range(papers)
    with st.container(key="filters"):
        st.markdown("<div class='f-title'>Filters</div>", unsafe_allow_html=True)
        with st.form("filters_form", border=False):
            years = st.slider("Year Range", min_year, max_year, (min_year, max_year), key="filter_year_range")
            st.markdown("<div class='f-label'>Category</div>", unsafe_allow_html=True)
            picked = [c for c in TOP_CATEGORIES if st.checkbox(c, key=f"cat_{c}")]
            others = st.checkbox("Others", key="cat_others")
            st.form_submit_button(
                "Apply Filters",
                type="primary",
                use_container_width=True,
                on_click=apply_filter_action,
            )
        st.button("Clear All", key="clear_filters", on_click=clear_filters, type="tertiary")
    selected = picked + (OTHER_CATEGORIES if others else [])
    return years, selected


def paper_card(paper, source, idx):
    title = esc(str(paper.get("title", "Untitled paper")))
    abstract = str(paper.get("abstract", "Abstract not available."))
    authors = str(paper.get("authors", "Authors not listed"))
    first_author = authors.split(",")[0].strip()
    author_text = f"{first_author} et al." if "," in authors else authors
    year = paper.get("year", "N/A")
    category = str(paper.get("category", "Uncategorized"))
    snippet = esc(abstract[:150]) + ("..." if len(abstract) > 150 else "")

    with st.container(key=f"card_{source}_{idx}"):
        c1, c2, c3 = st.columns([0.9, 6.4, 1.7])
        c1.markdown(thumb(), unsafe_allow_html=True)
        c2.markdown(
            f"<div class='p-title'>{title}</div>"
            f"<div class='p-meta'>{esc(author_text)} &bull; {esc(str(year))} &bull; {esc(category)} &nbsp;{source_badge(paper)}</div>"
            f"<div class='p-abs'>{snippet}</div>",
            unsafe_allow_html=True,
        )
        with c3:
            st.markdown(score_pill(paper), unsafe_allow_html=True)
            st.button("View Paper →", key=f"view_{source}_{idx}", type="primary",
                      use_container_width=True, on_click=open_paper, args=(paper,))


def pager(total_pages):
    if total_pages <= 1:
        return
    cur = st.session_state.page_num
    start = max(1, min(cur - 2, total_pages - 4))
    nums = list(range(start, min(total_pages, start + 4) + 1))
    with st.container(key="pager"):
        cols = st.columns([4] + [0.5] * (len(nums) + 2) + [4])
        cols[1].button("←", key="pg_prev", disabled=cur == 1, on_click=set_page_num, args=(cur - 1,))
        for i, n in enumerate(nums):
            cols[2 + i].button(str(n), key=f"pg_{n}", type="primary" if n == cur else "secondary",
                               on_click=set_page_num, args=(n,))
        cols[2 + len(nums)].button("→", key="pg_next", disabled=cur == total_pages,
                                   on_click=set_page_num, args=(cur + 1,))


# ---------------------------------------------------------------------------
# Chart helpers (inline SVG so they match the mockup)
# ---------------------------------------------------------------------------
def line_chart_svg(labels, values, w=520, h=220):
    pl, pr, pt, pb = 38, 14, 12, 30
    vmax = max(values) if values else 1
    step = 10 ** max(0, len(str(int(vmax))) - 1)
    top = max(step, math.ceil(vmax / step) * step)
    n = len(values)
    pts = [(pl + i * (w - pl - pr) / max(1, n - 1), pt + (1 - v / top) * (h - pt - pb)) for i, v in enumerate(values)]
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"{path} L{pts[-1][0]:.1f},{h - pb} L{pts[0][0]:.1f},{h - pb} Z"
    grid = ""
    for k in range(5):
        y = pt + k * (h - pt - pb) / 4
        grid += (f'<line x1="{pl}" y1="{y:.1f}" x2="{w - pr}" y2="{y:.1f}" stroke="var(--line)"/>'
                 f'<text x="{pl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="var(--muted)">{int(top * (1 - k / 4))}</text>')
    every = max(1, n // 7)
    xl = "".join(f'<text x="{pts[i][0]:.1f}" y="{h - 8}" text-anchor="middle" font-size="10" fill="var(--muted)">{labels[i]}</text>'
                 for i in range(0, n, every))
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#641f2a"/>' for x, y in pts)
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Publication trend line chart">{grid}'
            f'<path d="{area}" fill="#641f2a" fill-opacity=".10"/><path d="{path}" fill="none" stroke="#641f2a" stroke-width="2"/>{dots}{xl}</svg>')


def donut_html(labels, shares, colors):
    r, c = 52, 2 * math.pi * 52
    acc, rings = 0.0, ""
    for s, col in zip(shares, colors):
        ln = c * s
        rings += (f'<circle cx="70" cy="70" r="{r}" fill="none" stroke="{col}" stroke-width="26" '
                  f'stroke-dasharray="{ln:.2f} {c - ln:.2f}" stroke-dashoffset="{-acc:.2f}"/>')
        acc += ln
    svg = f'<svg viewBox="0 0 140 140" width="150" role="img" aria-label="Top categories donut chart"><g transform="rotate(-90 70 70)">{rings}</g></svg>'
    legend = "".join(f"<div><i style='background:{col}'></i>{esc(lab)}<em>{s:.0%}</em></div>"
                     for lab, s, col in zip(labels, shares, colors))
    return f"<div style='display:flex;align-items:center;gap:1.4rem;flex-wrap:wrap'>{svg}<div class='legend'>{legend}</div></div>"


def metric_card(key, icon_name, value, label):
    with st.container(key=key):
        st.markdown(f"<div class='metric'><div class='feature-icon'>{icon(icon_name, 26, 'var(--burg)')}</div>"
                    f"<div><b>{value}</b><span>{label}</span></div></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
show_header()
page = st.session_state.page

if page == "Home":
    with st.container(key="hero"):
        st.markdown(
            "<div class='hero-title'>Discover the Latest<br>Research Papers</div>"
            "<div class='hero-sub'>Find relevant academic papers using the power of FAISS and ChromaDB</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        with st.container(key="hero_search"):
            with st.form("home_search_form", border=False):
                f1, f2 = st.columns([6, 1.3])
                query = f1.text_input("Research topic", placeholder="Enter your research topic...",
                                      label_visibility="collapsed")
                submitted = f2.form_submit_button("Search", type="primary", use_container_width=True)
        if submitted:
            run_search(query)
            st.rerun()

        with st.container(key="chips"):
            cols = st.columns([1.2, 1.05, 1.3, 0.6, 1.25, 3])
            cols[0].markdown("<div class='hero-label'>Popular Searches:</div>", unsafe_allow_html=True)
            for col, topic in zip(cols[1:5], POPULAR):
                col.button(topic, key=f"popular_{topic}", on_click=run_search,
                           args=(POPULAR_QUERY.get(topic, topic),), use_container_width=True)

    st.markdown(
        "<div class='features'>"
        f"<div class='feature'><div class='feature-icon'>{icon('dual', 22, 'var(--burg)')}</div><div><b>Dual Search</b><span>FAISS &amp; ChromaDB</span></div></div>"
        f"<div class='feature'><div class='feature-icon'>{icon('gear', 22, 'var(--burg)')}</div><div><b>Smart Results</b><span>Semantic Search</span></div></div>"
        f"<div class='feature'><div class='feature-icon'>{icon('shield', 22, 'var(--burg)')}</div><div><b>Reliable Sources</b><span>{len(papers):,}+ Papers</span></div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

elif page == "Search":
    st.write("")
    left, right = st.columns([1.05, 4], gap="medium")
    with left:
        year_values, selected_categories = render_filters()
    with right:
        with st.form("search_again_form", border=False):
            q1, q2 = st.columns([7, 1.2])
            query = q1.text_input(
                "Search topic",
                value=st.session_state.query,
                key="search_input",
                placeholder="Search a research topic...",
                label_visibility="collapsed",
            )
            submitted = q2.form_submit_button("Search", type="primary", use_container_width=True)
        if submitted:
            run_search(query)
            st.rerun()

        if not st.session_state.combined_results:
            st.info("Enter a research topic above to see relevant papers.")
        else:
            items = sort_results(apply_filters(st.session_state.combined_results, year_values, selected_categories),
                                 st.session_state.sort_by)
            h1, h2, h3 = st.columns([4.2, 0.8, 1.6])
            search_label = (
                st.session_state.query
                if st.session_state.query
                else "All papers"
            )

            h1.markdown(
                f"<h3 style='margin:0'>Combined Search Results</h3>"
                f"<div class='p-meta' style='margin-top:.3rem'>"
                f"{len(items)} papers · For: {esc(search_label)}</div>",
                unsafe_allow_html=True,
            )
            h2.markdown("<div class='sort-label'>Sort by:</div>", unsafe_allow_html=True)
            h3.selectbox("Sort by", ["Relevance", "Year (newest)", "Year (oldest)", "Title (A-Z)"],
                         label_visibility="collapsed", key="sort_by", on_change=reset_page_num)

            if not items:
                st.info("No papers match these filters. Try widening the year range or clearing the categories.")
            else:
                total_pages = max(1, math.ceil(len(items) / PAGE_SIZE))
                st.session_state.page_num = min(st.session_state.page_num, total_pages)
                s0 = (st.session_state.page_num - 1) * PAGE_SIZE
                for i, paper in enumerate(items[s0:s0 + PAGE_SIZE], start=s0):
                    paper_card(paper, "combined", i)
                pager(total_pages)

            if st.session_state.query:
                with st.expander("Compare FAISS and ChromaDB results"):
                    f_items = apply_filters(st.session_state.faiss_results, year_values, selected_categories)[:5]
                    c_items = apply_filters(st.session_state.chroma_results, year_values, selected_categories)[:5]
                    shared = {p["title"] for p in f_items} & {p["title"] for p in c_items}
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Overlap@5", f"{len(shared)} of 5")
                    m2.metric("FAISS top-5", len(f_items))
                    m3.metric("ChromaDB top-5", len(c_items))
                    col_f, col_c = st.columns(2)
                    col_f.markdown("**FAISS · ranked by similarity (higher is closer)**")
                    for n, pp in enumerate(f_items, 1):
                        sim = pp.get("similarity")
                        col_f.write(f"{n}. {pp.get('title', 'Untitled')}" + (f"  \n   similarity {float(sim):.4f}" if sim is not None else ""))
                    col_c.markdown("**ChromaDB · ranked by distance (lower is closer)**")
                    for n, pp in enumerate(c_items, 1):
                        dist = pp.get("distance")
                        col_c.write(f"{n}. {pp.get('title', 'Untitled')}" + (f"  \n   distance {float(dist):.4f}" if dist is not None else ""))
                    st.caption("The combined list uses Reciprocal Rank Fusion: each paper scores 1/(60 + rank) from each engine "
                               "that found it, so raw similarity and distance values are never mixed.")

elif page == "Paper details":
    paper = st.session_state.selected_paper
    st.write("")
    if not paper:
        st.info("Choose a paper from the search results to view its details.")
        st.button("Back to search", on_click=go, args=("Search",))
    else:
        with st.container(key="back"):
            st.button("← Back to Results", key="back_btn", on_click=go, args=("Search",), type="tertiary")
        url = str(paper.get("url", ""))
        badge = "arXiv" if "arxiv" in url.lower() else "Source"
        with st.container(key="detail"):
            c1, c2, c3 = st.columns([1.15, 3.5, 1.7], gap="large")
            c1.markdown(f"<div class='thumb-lg'><i></i><div class='src-badge'>{badge}</div></div>", unsafe_allow_html=True)
            with c2:
                st.markdown(
                    f"<div class='d-title'>{esc(str(paper.get('title', 'Untitled paper')))}</div>"
                    "<div class='d-meta'>"
                    f"<span>{icon('user', 17)}{esc(str(paper.get('authors', 'Authors not listed')).split(',')[0])}"
                    f"{' et al.' if ',' in str(paper.get('authors', '')) else ''}</span>"
                    f"<span>{icon('calendar', 17)}{esc(str(paper.get('year', 'N/A')))}</span>"
                    f"<span>{icon('folder', 17)}{esc(str(paper.get('category', 'Uncategorized')))}</span></div>"
                    "<h3 style='margin:.2rem 0'>Abstract</h3>"
                    f"<div class='d-abs'>{esc(str(paper.get('abstract', 'Abstract not available.')))}</div>",
                    unsafe_allow_html=True,
                )
                if url.startswith("http"):
                    st.link_button("View on arXiv ↗" if badge == "arXiv" else "View original paper ↗", url, type="primary")
            with c3:
                st.markdown(score_pill(paper).replace("class='score'", "class='score-lg'"), unsafe_allow_html=True)
                details = []
                if paper.get("similarity") is not None:
                    details.append(f"FAISS similarity {float(paper['similarity']):.4f}")
                if paper.get("distance") is not None:
                    details.append(f"ChromaDB distance {float(paper['distance']):.4f}")
                if details:
                    st.caption(" · ".join(details))
                st.write("")
                with st.container(key="related"):
                    st.markdown("<div class='panel-title'>Related Papers</div>", unsafe_allow_html=True)
                    related = [p for p in st.session_state.combined_results if p.get("title") != paper.get("title")][:3]
                    if not related:
                        st.caption("Run a search to discover related papers.")
                    for i, rel in enumerate(related):
                        r1, r2 = st.columns([6, 1])
                        r1.markdown("<div class='rel-row'><div class='thumb-sm'><i></i></div>"
                                    f"<div class='rel-title'>{esc(str(rel.get('title', 'Untitled paper'))[:70])}</div></div>",
                                    unsafe_allow_html=True)
                        r2.button("›", key=f"rel_{i}", on_click=open_paper, args=(rel,), type="tertiary")

elif page == "About":
    st.write("")
    st.markdown("<h2>About AI Research Paper Finder</h2>", unsafe_allow_html=True)
    st.markdown(
        "<div class='p-abs' style='max-width:720px;font-size:.95rem'>This app finds research papers by meaning, not just keywords. "
        "Each paper's title and abstract is turned into a vector with a sentence-embedding model. "
        "Your query is embedded the same way, and FAISS and ChromaDB each return the closest papers so you can compare them.</div>",
        unsafe_allow_html=True,
    )
    a, b, c = st.columns(3)
    for col, (ic, t, d) in zip([a, b, c], [
        ("dual", "FAISS", "Fast vector index for similarity search."),
        ("folder", "ChromaDB", "Vector database that stores text and metadata together."),
        ("doc", "Your papers", f"{len(papers):,} papers with title, abstract, authors, year and link."),
    ]):
        col.markdown(f"<div class='feature'><div class='feature-icon'>{icon(ic, 22, 'var(--burg)')}</div>"
                     f"<div><b>{t}</b><span>{d}</span></div></div>", unsafe_allow_html=True)

elif page == "Analytics":
    st.write("")
    nav, main = st.columns([1, 4.2], gap="large")
    with nav, st.container(key="analytics_nav"):
        for name in ["Analytics", "Overview", "Database Info", "Search Stats"]:
            st.button(name, key=f"an_{name}", on_click=set_section, args=(name,), use_container_width=True,
                      type="primary" if st.session_state.analytics_section == name else "tertiary")
    section = st.session_state.analytics_section
    year_series = pd.to_numeric(papers["year"], errors="coerce").dropna().astype(int)
    history = st.session_state.history
    avg_time = sum(h["time"] for h in history) / len(history) if history else None
    overlap = st.session_state.last_overlap

    with main:
        if section == "Analytics":
            st.markdown("<h2>Search Analytics</h2>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            with m1:
                metric_card("metric_a", "doc", f"{len(papers):,}", "Total Papers")
            with m2:
                metric_card("metric_b", "search", f"{overlap:.0%}" if overlap is not None else "—", "Overlap@5")
            with m3:
                metric_card("metric_c", "bolt", f"{avg_time:.1f}s" if avg_time is not None else "—", "Avg Search Time")

            ch1, ch2 = st.columns([1.35, 1])
            with ch1, st.container(key="metric_chart"):
                st.markdown("<div class='panel-title'>Publication Trends</div>", unsafe_allow_html=True)
                counts = year_series.value_counts().sort_index()
                if counts.empty:
                    st.caption("Publication year information is not available.")
                else:
                    st.markdown(line_chart_svg([str(y) for y in counts.index], counts.tolist()), unsafe_allow_html=True)
            with ch2, st.container(key="metric_donut"):
                st.markdown("<div class='panel-title'>Top Categories</div>", unsafe_allow_html=True)
                top3 = category_counts.head(3)
                rest = int(category_counts.iloc[3:].sum())
                labels = top3.index.tolist() + (["Others"] if rest else [])
                vals = top3.tolist() + ([rest] if rest else [])
                total = sum(vals) or 1
                st.markdown(donut_html(labels, [v / total for v in vals],
                                       ["#641f2a", "#7e8174", "#4a4e43", "#c9b99a"][:len(vals)]), unsafe_allow_html=True)

            with st.container(key="footer_band"):
                f1, f2 = st.columns([5, 1.3])
                f1.markdown(f"<div class='fb-wrap'>{icon('book', 36, '#f5efe3')}<div>"
                            "<div class='fb-title'>Smarter Search. Greater Discovery.</div>"
                            "<div class='fb-sub'>Your AI-powered research companion</div></div></div>", unsafe_allow_html=True)
                f2.button("Start Searching →", key="start_search", type="primary", on_click=go, args=("Search",),
                          use_container_width=True)

        elif section == "Overview":
            st.markdown("<h2>Overview</h2>", unsafe_allow_html=True)
            st.markdown("<div class='panel-title'>Papers per category</div>", unsafe_allow_html=True)
            st.bar_chart(category_counts, color="#641f2a")
            st.markdown("<div class='panel-title'>Papers per year</div>", unsafe_allow_html=True)
            st.bar_chart(year_series.value_counts().sort_index(), color="#7e8174")

        elif section == "Database Info":
            st.markdown("<h2>Database Info</h2>", unsafe_allow_html=True)
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Papers in dataset", f"{len(papers):,}")
            d2.metric("FAISS vectors", f"{getattr(faiss_index, 'ntotal', '—')}")
            try:
                chroma_total = chroma_collection.count()
            except Exception:
                chroma_total = "—"
            d3.metric("ChromaDB records", f"{chroma_total}")
            d4.metric("Embedding size", f"{getattr(faiss_index, 'd', '—')}")
            st.caption("Embedding model: all-MiniLM-L6-v2")

        else:
            st.markdown("<h2>Search Stats</h2>", unsafe_allow_html=True)
            if history:
                df = pd.DataFrame(history).rename(columns={
                    "query": "Query", "time": "Time (s)", "overlap": "Overlap@5", "timestamp": "When"})
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption("Overlap@5 measures agreement between FAISS and ChromaDB, not relevance accuracy.")
            else:
                st.caption("Your searches will appear here after you search for a topic.")

else:
    st.info("Page not found.")
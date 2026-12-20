"""Customer Churn & Lifetime Value dashboard (Online Retail II).

Every number comes from the project notebooks (04-07) or is computed live from data/customers.csv.
Run: streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title='Customer Churn & CLV', layout='wide', initial_sidebar_state='expanded')

# ---------- design system: "deep space" ----------
# chart palette, validated for a dark surface (lightness band, chroma, colour-blind separation, contrast)
BLUE, ORANGE, VIOLET, AQUA = '#4f8cff', '#e5652a', '#9a7cf0', '#1ea982'
GREY = '#6b7a99'                                               # neutral series / baseline
SEG_COLOR = {'Retain now': VIOLET, 'Protect & grow': BLUE, 'Automated win-back': ORANGE, 'Nurture': GREY}
# interface tokens
INK, INK_2, INK_3 = '#e6ecfa', '#9aa8c7', '#64739a'           # primary / secondary / muted text
GRID = 'rgba(148,163,200,0.14)'                                 # chart gridlines and shaded windows
SURFACE = '#0d1630'                                             # solid card surface (marker rings)
SEG_ORDER = ['Retain now', 'Protect & grow', 'Automated win-back', 'Nurture']
SEG_ACTION = {'Retain now': 'personal call or tailored offer', 'Protect & grow': 'key-account care, no discount',
              'Automated win-back': 'cheap automated e-mails', 'Nurture': 'standard newsletter'}


def rgba(hex_color, a):
    h = hex_color.lstrip('#')
    return f'rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})'


ICONS = {  # small line icons (24px grid)
    'users': '<path d="M16 19v-1.5a3.5 3.5 0 0 0-3.5-3.5h-5A3.5 3.5 0 0 0 4 17.5V19"/><circle cx="10" cy="7.5" r="3.5"/><path d="M20 19v-1.5a3.5 3.5 0 0 0-2.5-3.35M15.5 4.2a3.5 3.5 0 0 1 0 6.6"/>',
    'trend': '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    'coins': '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v6c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/><path d="M5 12v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6"/>',
    'alert': '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17.5v.01"/>',
    'target': '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="0.8"/>',
    'wallet': '<rect x="3" y="6" width="18" height="13" rx="2.5"/><path d="M16 12.5h2M3 9.5h18"/>',
    'spark': '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18M6 18l2.5-2.5M15.5 8.5L18 6"/>',
    'gain': '<path d="M4 20h16"/><path d="M6 16l4-5 3 3 5-7"/>',
    'person': '<circle cx="12" cy="8" r="4"/><path d="M4 20c1.5-3.5 4.5-5 8-5s6.5 1.5 8 5"/>',
    'pulse': '<path d="M3 12h4l2.5-6 4 12 2.5-6H21"/>',
    'heart': '<path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z"/>',
    'flag': '<path d="M5 21V4M5 4h11l-2 4 2 4H5"/>',
    'calendar': '<rect x="3.5" y="5" width="17" height="15" rx="2.5"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
}


def icon(name, color=BLUE, size=18):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def sparkline(values, color=BLUE, w=120, h=40):
    v = np.asarray(values, dtype=float)
    if len(v) < 2 or np.ptp(v) == 0:
        return ''
    x = np.linspace(0, w, len(v))
    y = h - 4 - (v - v.min()) / np.ptp(v) * (h - 8)
    pts = ' '.join(f'{a:.1f},{b:.1f}' for a, b in zip(x, y))
    gid = f'g{abs(hash(pts)) % 10**8}'
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{color}" stop-opacity="0.45"/><stop offset="1" stop-color="{color}" stop-opacity="0"/>'
            f'</linearGradient></defs><polygon points="0,{h} {pts} {w},{h}" fill="url(#{gid})"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/></svg>')


def meter(share, color=BLUE):
    share = float(np.clip(share, 0, 1))
    return (f'<div class="meter"><div style="width:{share * 100:.1f}%;background:linear-gradient(90deg,{rgba(color, 0.55)},{color});'
            f'box-shadow:0 0 12px {rgba(color, 0.6)}"></div></div>')


def minihist(values, color=BLUE, w=120, h=40, bins=18):
    v = np.log10(np.clip(np.asarray(values, dtype=float), 1, None))
    counts, _ = np.histogram(v, bins=bins)
    if counts.max() == 0:
        return ''
    bw = w / bins
    bars = ''.join(f'<rect x="{i * bw + 1:.1f}" y="{h - c / counts.max() * (h - 2):.1f}" width="{bw - 2:.1f}" '
                   f'height="{c / counts.max() * (h - 2):.1f}" rx="1.5" fill="{color}" opacity="{0.35 + 0.65 * c / counts.max():.2f}"/>'
                   for i, c in enumerate(counts))
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{bars}</svg>'


st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select, [data-testid="stWidgetLabel"] {{
  font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important; font-feature-settings: 'tnum' 1;
}}
.stApp {{
  background:
    radial-gradient(1100px 520px at 78% 8%, rgba(37,99,235,0.45), transparent 62%),
    radial-gradient(700px 380px at 96% 30%, rgba(99,102,241,0.30), transparent 65%),
    radial-gradient(900px 600px at 40% 120%, rgba(29,78,216,0.28), transparent 65%),
    radial-gradient(600px 400px at 0% 0%, rgba(15,23,42,0.9), transparent 70%),
    linear-gradient(180deg, #040817 0%, #071027 50%, #050b1c 100%);
  background-attachment: fixed;
}}
.stApp::before {{content: ''; position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: 0.35;
  background-image: radial-gradient(rgba(148,180,255,0.5) 0.6px, transparent 0.7px); background-size: 3px 3px;
  mask-image: radial-gradient(900px 500px at 75% 15%, #000, transparent 70%);
  -webkit-mask-image: radial-gradient(900px 500px at 75% 15%, #000, transparent 70%);}}
header[data-testid="stHeader"] {{background: transparent; height: 0;}}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer {{display: none !important;}}
.block-container {{padding: 1.8rem 2.6rem 3rem; max-width: 1400px; position: relative; z-index: 1;}}

/* luminous waves, top right */
.waves {{position: fixed; top: -30px; left: 0; width: 100vw; height: 520px; z-index: 0;
  pointer-events: none; opacity: 1; animation: drift 14s ease-in-out infinite alternate;}}
@keyframes drift {{from {{transform: translateY(0) scaleY(1);}} to {{transform: translateY(10px) scaleY(1.06);}}}}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{
  background:
    radial-gradient(circle at -25% 118%, rgba(8,15,34,0) 0, rgba(8,15,34,0) 38%, rgba(147,197,253,0.75) 39.2%, rgba(59,130,246,0.45) 41%, rgba(37,99,235,0.18) 46%, transparent 58%),
    radial-gradient(circle at -25% 118%, rgba(30,64,175,0.55) 0, rgba(15,30,80,0.35) 30%, transparent 39%),
    radial-gradient(500px 360px at 0% 100%, rgba(59,130,246,0.25), transparent 70%),
    linear-gradient(180deg, #080f22 0%, #070d1e 100%);
  border-right: 1px solid rgba(120,150,230,0.12); width: 270px !important;}}
section[data-testid="stSidebar"] > div {{padding-top: 0.4rem;}}
section[data-testid="stSidebar"] * {{color: #c7d2ea;}}
.brand {{display: flex; align-items: center; gap: 13px; padding: 4px 4px 26px;}}
.brand .mark {{width: 44px; height: 44px; border-radius: 13px; display: flex; align-items: center; justify-content: center;
  background: linear-gradient(140deg, #60a5fa 0%, #2563eb 55%, #1e3a8a 100%);
  box-shadow: 0 0 0 1px rgba(147,197,253,0.35) inset, 0 10px 30px -6px rgba(37,99,235,0.75);}}
.brand .name {{font-family: 'Space Grotesk', 'Inter', sans-serif; font-weight: 600; font-size: 1.05rem; color: #f5f8ff !important; line-height: 1.15;}}
.brand .tag {{font-size: 0.72rem; color: #7d8bb0 !important; margin-top: 3px;}}
.nav-label {{font-size: 0.66rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; color: #5b6a91 !important; padding: 0 10px 10px;}}
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{display: none !important;}}
section[data-testid="stSidebar"] {{transform: none !important; min-width: 270px !important; visibility: visible !important;}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] {{margin-bottom: -6px;}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button {{
  justify-content: flex-start; padding: 12px 16px; min-height: 48px; border-radius: 13px; width: 100%;
  background: transparent; border: 1px solid transparent; color: #9aa8c7; transition: all 0.2s ease;}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button > div {{justify-content: flex-start; gap: 12px;}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button p {{font-size: 0.95rem; font-weight: 500; color: #9aa8c7 !important;}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button [data-testid="stIconMaterial"] {{font-size: 1.3rem; color: #6f7ea6 !important;}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {{background: rgba(79,140,255,0.09); border-color: rgba(79,140,255,0.18);}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button:hover p {{color: #e6ecfa !important;}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"],
section[data-testid="stSidebar"] [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] {{
  background: linear-gradient(100deg, #3b82f6 0%, #2563eb 55%, #1d4ed8 100%); border-color: rgba(147,197,253,0.4);
  box-shadow: 0 12px 30px -8px rgba(37,99,235,0.85), inset 0 1px 0 rgba(255,255,255,0.2);}}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] p,
section[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] [data-testid="stIconMaterial"],
section[data-testid="stSidebar"] [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] p,
section[data-testid="stSidebar"] [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"] {{color: #ffffff !important;}}
.side-card {{margin-top: 34px; padding: 18px 18px 16px; border-radius: 16px; position: relative; overflow: hidden;
  background: linear-gradient(160deg, rgba(37,99,235,0.28), rgba(15,23,52,0.55)); border: 1px solid rgba(120,160,255,0.22);
  backdrop-filter: blur(10px);}}
.side-card .t {{font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 0.95rem; color: #f5f8ff !important; line-height: 1.3;}}
.side-card .s {{font-size: 0.75rem; color: #9aa8c7 !important; line-height: 1.6; margin-top: 8px;}}
.side-card b {{color: #dbe6ff !important; font-weight: 600;}}

/* ---------- page header ---------- */
.page-head {{display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 26px; animation: rise 0.5s ease both;}}
.eyebrow {{display: inline-flex; align-items: center; gap: 8px; padding: 6px 13px; border-radius: 999px; font-size: 0.76rem; font-weight: 500;
  color: #dbe6ff; background: rgba(79,140,255,0.10); border: 1px solid rgba(120,160,255,0.22); backdrop-filter: blur(8px);}}
.eyebrow i {{width: 7px; height: 7px; border-radius: 50%; background: {BLUE}; box-shadow: 0 0 10px {BLUE}; display: inline-block;}}
.page-title {{font-family: 'Space Grotesk', 'Inter', sans-serif; font-size: 2.9rem; font-weight: 700; letter-spacing: -0.035em;
  line-height: 1.05; margin-top: 6px; background: linear-gradient(180deg, #ffffff 30%, #b9cdfa 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;}}
.page-sub {{font-size: 0.95rem; color: {INK_2}; margin-top: 12px; font-weight: 400;}}
.accent-bar {{width: 72px; height: 3px; border-radius: 3px; margin-top: 16px; background: linear-gradient(90deg, {BLUE}, rgba(79,140,255,0));
  box-shadow: 0 0 14px rgba(79,140,255,0.7);}}
.head-right {{display: flex; align-items: center; gap: 14px; padding-top: 4px;}}
.date-pill {{display: inline-flex; align-items: center; gap: 9px; padding: 10px 16px; border-radius: 12px; font-size: 0.82rem; font-weight: 500;
  color: #e6ecfa; background: rgba(13,22,48,0.6); border: 1px solid rgba(120,160,255,0.22); backdrop-filter: blur(10px);}}
.avatar {{width: 42px; height: 42px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 600;
  font-size: 0.85rem; color: #fff; background: linear-gradient(140deg, #818cf8, #4f46e5); box-shadow: 0 6px 20px -4px rgba(99,102,241,0.7);}}
@keyframes rise {{from {{opacity: 0; transform: translateY(8px);}} to {{opacity: 1; transform: none;}}}}

/* ---------- glass surfaces ---------- */
.kpi, .seg, [class*="st-key-card"], [data-testid="stDataFrame"] {{
  background: linear-gradient(160deg, rgba(22,34,70,0.72) 0%, rgba(11,19,42,0.72) 100%) !important;
  border: 1px solid rgba(120,160,255,0.14) !important; border-radius: 18px !important;
  box-shadow: 0 24px 48px -28px rgba(0,0,0,0.8), inset 0 1px 0 rgba(255,255,255,0.05);
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);}}
[class*="st-key-card"] {{padding: 10px 12px !important; transition: border-color 0.25s ease, box-shadow 0.25s ease; animation: rise 0.55s ease both;}}
[class*="st-key-card"]:hover {{border-color: rgba(120,160,255,0.3) !important; box-shadow: 0 30px 60px -30px rgba(37,99,235,0.45), inset 0 1px 0 rgba(255,255,255,0.06);}}
[data-testid="stDataFrame"] {{overflow: hidden; padding: 4px;}}

/* ---------- sections ---------- */
.section {{display: flex; align-items: center; gap: 12px; margin: 34px 0 10px;}}
.section .ico {{width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
  background: rgba(79,140,255,0.12); border: 1px solid rgba(120,160,255,0.2);}}
.section h3 {{font-family: 'Space Grotesk', 'Inter', sans-serif; font-size: 1.15rem !important; font-weight: 600 !important; color: {INK} !important;
  margin: 0 !important; padding: 0 !important; letter-spacing: -0.01em;}}
.subhead {{font-size: 0.88rem; font-weight: 600; color: {INK}; margin: 2px 0 10px;}}
.note {{color: {INK_2}; font-size: 0.8rem; line-height: 1.6;}}

/* ---------- KPI cards ---------- */
.kpi {{padding: 20px 22px 18px; height: 100%; position: relative; overflow: hidden; animation: rise 0.5s ease both;
  transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;}}
.kpi::before {{content: ''; position: absolute; inset: 0 0 auto 0; height: 1px;
  background: linear-gradient(90deg, transparent, var(--accent, {BLUE}), transparent); opacity: 0.8;}}
.kpi::after {{content: ''; position: absolute; width: 180px; height: 180px; right: -60px; bottom: -90px; border-radius: 50%;
  background: radial-gradient(circle, var(--glow, rgba(79,140,255,0.22)), transparent 70%); pointer-events: none;}}
.kpi:hover {{transform: translateY(-3px); border-color: rgba(120,160,255,0.32) !important;}}
.kpi .top {{display: flex; align-items: center; gap: 10px;}}
.kpi .badge {{width: 32px; height: 32px; border-radius: 9px; display: flex; align-items: center; justify-content: center;
  background: var(--badge, rgba(79,140,255,0.14)); border: 1px solid rgba(255,255,255,0.06);}}
.kpi .label {{color: #c3cee8; font-size: 0.7rem; line-height: 1.3; font-weight: 600; text-transform: uppercase; letter-spacing: 0.09em;}}
.kpi .mid {{display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 6px 10px; margin-top: 14px;}}
.kpi .viz svg {{max-width: 100%;}}
.kpi .value {{font-family: 'Space Grotesk', 'Inter', sans-serif; color: #ffffff; font-size: clamp(1.5rem, 2.1vw, 2.15rem); font-weight: 600;
  letter-spacing: -0.03em; line-height: 1.05; white-space: nowrap;}}
.kpi .value.text {{font-size: clamp(1.1rem, 1.45vw, 1.45rem); white-space: normal; line-height: 1.2;}}

.kpi .viz {{position: relative; z-index: 1; margin-bottom: -2px; flex: 0 1 120px; min-width: 70px;}}
.kpi .sub {{color: {INK_2}; font-size: 0.78rem; margin-top: 10px; line-height: 1.45; position: relative; z-index: 1;}}
.meter {{width: 100%; max-width: 120px; height: 6px; border-radius: 6px; background: rgba(148,163,200,0.14); overflow: hidden; margin-bottom: 10px;}}
.meter > div {{height: 100%; border-radius: 6px;}}

/* ---------- segment tiles ---------- */
.seg {{padding: 22px 24px 18px; height: 100%; position: relative; overflow: hidden; animation: rise 0.55s ease both;
  transition: transform 0.25s ease, border-color 0.25s ease;}}
.seg:hover {{transform: translateY(-3px); border-color: rgba(120,160,255,0.32) !important;}}
.seg .stripe {{position: absolute; left: 0; top: 18px; bottom: 18px; width: 3px; border-radius: 3px;}}
.seg .head {{display: flex; justify-content: space-between; align-items: flex-start;}}
.seg .name {{font-family: 'Space Grotesk', 'Inter', sans-serif; font-weight: 600; font-size: 1.12rem; color: #fff; letter-spacing: -0.01em;}}
.seg .act {{font-size: 0.8rem; color: {INK_2}; margin: 4px 0 14px;}}
.seg .big {{font-family: 'Space Grotesk', sans-serif; font-size: 1.9rem; font-weight: 600; color: #fff; line-height: 1; text-align: right;}}
.seg .big small {{display: block; font-family: 'Inter', sans-serif; font-size: 0.66rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; color: {INK_3}; margin-top: 6px;}}
.seg .row {{display: flex; justify-content: space-between; font-size: 0.84rem; color: {INK_2}; padding: 8px 0;
  border-top: 1px solid rgba(148,163,200,0.10);}}
.seg .row b {{font-size: 0.92rem; font-weight: 600; color: {INK};}}

/* ---------- inputs ---------- */
[data-testid="stWidgetLabel"] p {{font-size: 0.8rem !important; font-weight: 500; color: {INK_2} !important;}}
[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"] {{border-radius: 12px !important;
  background: rgba(13,22,48,0.7) !important; border: 1px solid rgba(120,160,255,0.18) !important;}}
.stSlider [role="slider"] {{box-shadow: 0 0 0 5px rgba(79,140,255,0.18), 0 0 16px rgba(79,140,255,0.7) !important;}}
.stDownloadButton button {{background: linear-gradient(100deg, #3b82f6, #1d4ed8); color: #fff; border: 1px solid rgba(147,197,253,0.35);
  border-radius: 12px; padding: 0.6rem 1.2rem; font-weight: 500; box-shadow: 0 10px 26px -10px rgba(37,99,235,0.8);
  transition: transform 0.2s ease, box-shadow 0.2s ease;}}
.stDownloadButton button:hover {{transform: translateY(-2px); color: #fff; border-color: rgba(191,219,254,0.6);
  box-shadow: 0 16px 34px -12px rgba(37,99,235,0.95);}}
.stDownloadButton button p {{color: #fff !important;}}
.insights {{display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin: 18px 0 22px; animation: rise 0.5s ease both;}}
.ins {{padding: 14px 16px; border-radius: 14px; font-size: 0.86rem; line-height: 1.5; color: {INK_2};
  background: rgba(13,22,48,0.55); border: 1px solid rgba(120,160,255,0.14); border-left: 3px solid var(--c, {BLUE});}}
.ins b {{color: {INK}; font-weight: 600;}}
@media (max-width: 900px) {{.block-container {{padding: 1.2rem 1rem 2rem;}} .page-title {{font-size: 2.1rem;}} .head-right {{display: none;}}}}
.foot {{margin-top: 44px; padding-top: 18px; border-top: 1px solid rgba(148,163,200,0.10);}}
</style>""", unsafe_allow_html=True)

# decorative light waves (pure SVG, behind the content)
st.markdown("""
<svg class="waves" viewBox="0 0 1600 520" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="wv1" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#1d4ed8" stop-opacity="0"/><stop offset="0.35" stop-color="#2563eb" stop-opacity="0.35"/>
      <stop offset="0.62" stop-color="#60a5fa" stop-opacity="0.9"/><stop offset="0.8" stop-color="#bfdbfe" stop-opacity="1"/>
      <stop offset="1" stop-color="#93c5fd" stop-opacity="0.5"/>
    </linearGradient>
    <linearGradient id="wv2" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#4f46e5" stop-opacity="0"/><stop offset="0.5" stop-color="#6366f1" stop-opacity="0.5"/>
      <stop offset="0.85" stop-color="#a5b4fc" stop-opacity="0.8"/><stop offset="1" stop-color="#c7d2fe" stop-opacity="0.3"/>
    </linearGradient>
    <linearGradient id="fadeL" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.3" stop-color="#fff" stop-opacity="0.6"/><stop offset="0.55" stop-color="#fff" stop-opacity="1"/>
    </linearGradient>
    <mask id="m"><rect width="1600" height="520" fill="url(#fadeL)"/></mask>
    <radialGradient id="halo" cx="0.72" cy="0.42" r="0.4"><stop offset="0" stop-color="#3b82f6" stop-opacity="0.45"/><stop offset="1" stop-color="#3b82f6" stop-opacity="0"/></radialGradient>
    <filter id="glow" x="-10%" y="-60%" width="120%" height="220%"><feGaussianBlur stdDeviation="5" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    <filter id="soft"><feGaussianBlur stdDeviation="22"/></filter>
  </defs>
  <g mask="url(#m)">
    <ellipse cx="1150" cy="200" rx="520" ry="150" fill="url(#halo)"/>
    <path d="M0 400 C 380 395, 620 300, 820 262 S 1180 120, 1600 80 L 1600 140 C 1200 175, 1000 260, 820 300 S 380 430, 0 440 Z" fill="#3b82f6" opacity="0.22" filter="url(#soft)"/>
    <g filter="url(#glow)" fill="none"><path d="M0 360 C 380 355, 620 295, 820 255 S 1180 110, 1600 70" stroke="url(#wv2)" stroke-width="0.8" opacity="0.75"/><path d="M0 364 C 380 359, 620 298, 820 258 S 1180 114, 1600 76" stroke="url(#wv1)" stroke-width="0.8" opacity="0.79"/><path d="M0 368 C 380 363, 620 301, 820 261 S 1180 118, 1600 81" stroke="url(#wv1)" stroke-width="1.6" opacity="0.82"/><path d="M0 372 C 380 367, 620 305, 820 265 S 1180 122, 1600 87" stroke="url(#wv2)" stroke-width="2.6" opacity="0.86"/><path d="M0 376 C 380 371, 620 308, 820 268 S 1180 126, 1600 92" stroke="url(#wv1)" stroke-width="1.6" opacity="0.89"/><path d="M0 381 C 380 376, 620 311, 820 271 S 1180 131, 1600 98" stroke="url(#wv1)" stroke-width="0.8" opacity="0.87"/><path d="M0 385 C 380 380, 620 314, 820 274 S 1180 135, 1600 104" stroke="url(#wv2)" stroke-width="0.8" opacity="0.84"/><path d="M0 389 C 380 384, 620 318, 820 278 S 1180 139, 1600 109" stroke="url(#wv1)" stroke-width="0.8" opacity="0.80"/><path d="M0 393 C 380 388, 620 321, 820 281 S 1180 143, 1600 115" stroke="url(#wv1)" stroke-width="1.6" opacity="0.77"/><path d="M0 397 C 380 392, 620 324, 820 284 S 1180 147, 1600 120" stroke="url(#wv2)" stroke-width="0.8" opacity="0.73"/><path d="M0 401 C 380 396, 620 327, 820 287 S 1180 151, 1600 126" stroke="url(#wv1)" stroke-width="0.8" opacity="0.70"/><path d="M0 405 C 380 400, 620 331, 820 291 S 1180 155, 1600 131" stroke="url(#wv1)" stroke-width="0.8" opacity="0.66"/><path d="M0 409 C 380 404, 620 334, 820 294 S 1180 159, 1600 137" stroke="url(#wv2)" stroke-width="0.8" opacity="0.63"/><path d="M0 414 C 380 409, 620 337, 820 297 S 1180 164, 1600 143" stroke="url(#wv1)" stroke-width="0.8" opacity="0.59"/><path d="M0 418 C 380 413, 620 340, 820 300 S 1180 168, 1600 148" stroke="url(#wv1)" stroke-width="0.8" opacity="0.56"/><path d="M0 422 C 380 417, 620 344, 820 304 S 1180 172, 1600 154" stroke="url(#wv2)" stroke-width="0.8" opacity="0.52"/><path d="M0 426 C 380 421, 620 347, 820 307 S 1180 176, 1600 159" stroke="url(#wv1)" stroke-width="0.8" opacity="0.49"/><path d="M0 430 C 380 425, 620 350, 820 310 S 1180 180, 1600 165" stroke="url(#wv1)" stroke-width="0.8" opacity="0.45"/></g>
  </g>
</svg>""", unsafe_allow_html=True)


def kpi(col, label, value, sub='', ico='spark', accent=BLUE, viz=''):
    col.markdown(f'<div class="kpi" style="--accent:{accent};--glow:{rgba(accent, 0.20)};--badge:{rgba(accent, 0.16)}">'
                 f'<div class="top"><div class="badge">{icon(ico, accent, 17)}</div><div class="label">{label}</div></div>'
                 f'<div class="mid"><div class="value{" text" if len(str(value)) > 8 and not str(value)[:1].isdigit() and not str(value).startswith("£") else ""}" title="{value}">{value}</div><div class="viz">{viz}</div></div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


SECTION_ICON = {'Retention action matrix': 'target', 'Model comparison': 'pulse', 'Model validation on the 90-day holdout': 'flag',
                'Largest margins at risk': 'alert'}


def section(title):
    st.markdown(f'<div class="section"><div class="ico">{icon(SECTION_ICON.get(title, "spark"), BLUE, 17)}</div>'
                f'<h3>{title}</h3></div>', unsafe_allow_html=True)


_cards = iter(range(10_000))


def card_chart(where, fig):
    # every chart sits in the same glass card
    with where.container(border=True, key=f'card_{next(_cards)}'):
        st.plotly_chart(fig, width='stretch', config={'displaylogo': False, 'modeBarButtonsToRemove': ['lasso2d', 'select2d']})


def style(fig, title=None, subtitle=None, height=380):
    text = f'<b>{title}</b>' if title else None
    if title and subtitle:
        text += f'<br><span style="font-size:12px;color:{INK_2};font-weight:normal">{subtitle}</span>'
    fig.update_layout(title=dict(text=text, x=0.005, xanchor='left', y=0.97, yanchor='top',
                                 font=dict(size=15, color='#ffffff', family='Space Grotesk, Inter, sans-serif')),
                      height=height, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(family='Inter, -apple-system, Segoe UI, sans-serif', size=11.5, color=INK_2),
                      margin=dict(l=8, r=14, t=82 if title else 20, b=8),
                      legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='right', x=1, bgcolor='rgba(0,0,0,0)',
                                  font=dict(size=11, color=INK_2), itemsizing='constant'),
                      hoverlabel=dict(bgcolor='#0f1b3a', bordercolor='#2f4f96', font=dict(size=12, color=INK, family='Inter, sans-serif')),
                      bargap=0.3, barcornerradius=4, transition=dict(duration=350, easing='cubic-in-out'))
    if any(t.type == 'histogram' for t in fig.data):
        fig.update_layout(bargap=0.05, barcornerradius=0)
    fig.update_xaxes(showgrid=False, showline=True, linecolor='rgba(148,163,200,0.18)', ticks='', zeroline=False,
                     tickfont=dict(size=11, color=INK_3), title_font=dict(size=11.5, color=INK_2), title_standoff=12)
    fig.update_yaxes(gridcolor=GRID, showline=False, ticks='', zeroline=False,
                     tickfont=dict(size=11, color=INK_3), title_font=dict(size=11.5, color=INK_2), title_standoff=10)
    return fig


def gbp(x, k=False):
    if k and abs(x) >= 1e6:
        return f'£{x / 1e6:,.2f}M'
    if k and abs(x) >= 1e4:
        return f'£{x / 1e3:,.0f}k'
    return f'£{x:,.0f}' if x >= 0 else f'−£{-x:,.0f}'


# ---------- data ----------
DATA = Path(__file__).parent / 'data'


@st.cache_data
def load():
    cust = pd.read_csv(DATA / 'customers.csv', index_col='Customer ID', parse_dates=['first_purchase', 'last_purchase'])
    monthly = pd.read_csv(DATA / 'monthly.csv', parse_dates=['month'])
    cm = pd.read_csv(DATA / 'customer_months.csv', parse_dates=['month'])
    return cust, monthly, cm


cust, monthly, cm = load()
CUTOFF = pd.Timestamp('2011-09-10')

# ---------- sidebar navigation ----------
PAGES = {'Overview': ':material/home:', 'Churn risk': ':material/query_stats:',
         'Customer value': ':material/savings:', 'Targeting simulator': ':material/tune:',
         'Customer lookup': ':material/person_search:'}
PAGE_SUB = {'Overview': 'Who is leaving, what they are worth and where the retention effort should go.',
            'Churn risk': 'How well the churn model ranks and calibrates risk.',
            'Customer value': 'Lifetime value from BG/NBD × Gamma-Gamma, checked on the holdout.',
            'Targeting simulator': 'Change the assumptions and watch who is worth contacting.',
            'Customer lookup': 'Scores and purchase history of one customer.'}
with st.sidebar:
    st.markdown('<div class="brand"><div class="mark"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" '
                'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.8l8 4.6v9.2l-8 4.6-8-4.6V7.4z"/>'
                '<path d="M12 12l8-4.6M12 12v9.2M12 12L4 7.4"/></svg></div>'
                '<div><div class="name">Customer<br>Intelligence</div><div class="tag">Churn · Lifetime value</div></div></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="nav-label">Analytics</div>', unsafe_allow_html=True)
    if 'page' not in st.session_state:
        st.session_state['page'] = 'Overview'
    for p, ic in PAGES.items():
        st.button(p, key='nav_' + p.lower().replace(' ', '_'), icon=ic, width='stretch',
                  type='primary' if st.session_state['page'] == p else 'secondary',
                  on_click=lambda p=p: st.session_state.update(page=p))
    page = st.session_state['page']
    st.markdown(f'<div class="side-card"><div class="t">Online Retail II (UCI)</div>'
                f'<div class="s">UK online gift wholesaler<br>Dec 2009 – Dec 2011<br>'
                f'Scoring cutoff <b>{CUTOFF:%d %b %Y}</b><br><b>{len(cust):,}</b> active customers</div></div>', unsafe_allow_html=True)

# ---------- page header ----------
st.markdown(f"""<div class="page-head"><div>
  <div class="page-title">{page}</div>
  <div class="page-sub">{PAGE_SUB[page]}</div>
  <div class="accent-bar"></div></div>
  <div class="head-right"><div class="date-pill">{icon('calendar', '#c7d2ea', 16)}Cutoff {CUTOFF:%d %b %Y}</div><div class="avatar">YM</div></div>
  </div>""", unsafe_allow_html=True)

# =====================================================================
if page == 'Overview':
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, 'Active customers', f'{len(cust):,}', 'bought in the 12 months before the cutoff',
        'users', BLUE, sparkline(monthly.loc[monthly['month'] < CUTOFF, 'customers'], BLUE))
    kpi(c2, 'Churn rate', f"{cust['churn'].mean():.1%}", 'no order in the 90 days after the cutoff',
        'trend', ORANGE, meter(cust['churn'].mean(), ORANGE))
    kpi(c3, '12-month margin CLV', gbp(cust['clv_12m'].sum(), k=True), 'BG/NBD × Gamma-Gamma, 30% margin',
        'coins', AQUA, minihist(cust['clv_12m'], AQUA))
    risk_total = cust['margin_at_risk'].sum()
    kpi(c4, 'Margin at risk', gbp(risk_total, k=True), f"{risk_total / cust['clv_12m'].sum():.1%} of the CLV · P(churn) × CLV",
        'alert', VIOLET, meter(risk_total / cust['clv_12m'].sum(), VIOLET))

    seg0 = cust.groupby('segment')['margin_at_risk'].sum().reindex(SEG_ORDER).fillna(0)
    top_seg = seg0.idxmax()
    top10 = cust['margin_at_risk'].nlargest(int(len(cust) * 0.1)).sum() / risk_total
    ctry = cust.groupby('country')['margin_at_risk'].sum().nlargest(2)
    st.markdown(f'''<div class="insights">
      <div class="ins" style="--c:{SEG_COLOR[top_seg]}"><b>{top_seg}</b> holds {seg0[top_seg] / risk_total:.0%} of the margin at risk:
        {SEG_ACTION[top_seg]}.</div>
      <div class="ins" style="--c:{ORANGE}">The 10% most exposed customers hold only <b>{top10:.0%}</b> of the margin at risk:
        the risk is spread out, so a ranking rule beats a short VIP list.</div>
      <div class="ins" style="--c:{AQUA}"><b>{ctry.index[0]}</b> carries {ctry.iloc[0] / risk_total:.0%} of the margin at risk,
        then {ctry.index[1]} ({ctry.iloc[1] / risk_total:.0%}).</div></div>''', unsafe_allow_html=True)

    last = monthly['month'].max()
    partial = monthly['month'] == last          # the data stops on 9 Dec 2011: the last month is incomplete
    fig = go.Figure()
    fig.add_vrect(x0=CUTOFF, x1=monthly['month'].max() + pd.offsets.MonthEnd(0), fillcolor=GRID, opacity=0.6, line_width=0, layer='below')
    fig.add_bar(x=monthly['month'], y=monthly['revenue'], marker_color=[rgba(BLUE, 0.35) if p else BLUE for p in partial],
                marker_line=dict(color=[BLUE if p else 'rgba(0,0,0,0)' for p in partial], width=1), name='revenue',
                hovertemplate='%{x|%b %Y}<br>£%{y:,.0f}<extra></extra>')
    fig.add_annotation(x=CUTOFF, y=1.02, yref='paper', text='cutoff · holdout', showarrow=False, xanchor='left',
                       font=dict(size=11, color=INK_2))
    fig.update_yaxes(tickprefix='£', tickformat=',.0f')
    card_chart(st, style(fig, 'Monthly revenue', 'shaded: the 90-day window used to observe churn · last bar: incomplete month (data ends 9 Dec 2011)', 330))

    section('Retention action matrix')
    st.markdown('<span class="note">Segments: churn probability 0.5 × median 12-month CLV. Shade = share of the total margin at risk.</span>',
                unsafe_allow_html=True)
    seg = cust.groupby('segment').agg(n=('clv_12m', 'size'), clv=('clv_12m', 'sum'), risk=('margin_at_risk', 'sum'))
    seg = seg.reindex(SEG_ORDER).fillna(0)
    share_risk = seg['risk'] / seg['risk'].sum()
    layout = [['Protect & grow', 'Retain now'], ['Nurture', 'Automated win-back']]
    for row in layout:
        cols = st.columns(2)
        for col, name in zip(cols, row):
            lvl = share_risk[name] / share_risk.max() if share_risk.max() > 0 else 0
            c = SEG_COLOR[name]
            r = seg.loc[name]
            col.markdown(f"""<div class="seg" style="background:linear-gradient(150deg,{rgba(c, 0.06 + 0.34 * lvl)} 0%,rgba(11,19,42,0.72) 70%) !important">
                <div class="stripe" style="background:{c};box-shadow:0 0 14px {c}"></div>
                <div class="head"><div><div class="name">{name}</div><div class="act">{SEG_ACTION[name]}</div></div>
                <div class="big">{share_risk[name]:.0%}<small>of margin at risk</small></div></div>
                {meter(share_risk[name], c).replace('width:120px', '')}
                <div class="row"><span>customers</span><b>{int(r['n']):,} ({r['n'] / seg['n'].sum():.0%})</b></div>
                <div class="row"><span>share of CLV</span><b>{r['clv'] / seg['clv'].sum():.0%}</b></div>
                <div class="row"><span>share of margin at risk</span><b>{share_risk[name]:.0%}</b></div>
                </div>""", unsafe_allow_html=True)
        st.write('')
    st.markdown('<span class="note">Top row: CLV above the median · right column: churn probability ≥ 0.5.</span>',
                unsafe_allow_html=True)

# =====================================================================
if page == 'Churn risk':
    section('Model comparison')
    models = pd.DataFrame({
        'model': ['Logistic regression + tenure spline (chosen)', 'LightGBM', 'XGBoost', 'Logistic regression (linear)'],
        'ROC-AUC, repeated CV (5×5)': [0.778, 0.774, 0.773, 0.770],
        'difference vs chosen (corrected t-test)': ['—', 'p = 0.29', 'p = 0.14', 'p < 0.0001'],
    })
    st.dataframe(models, hide_index=True, width='stretch',
                 column_config={'ROC-AUC, repeated CV (5×5)': st.column_config.NumberColumn(format='%.3f')})
    v1, v2, v3 = st.columns(3)
    kpi(v1, 'Held-out test set', '0.769', 'ROC-AUC, 95% CI 0.738–0.800', 'flag', BLUE)
    kpi(v2, 'Out-of-time', '0.769', 'trained on June, applied to September', 'calendar', VIOLET)
    kpi(v3, 'Out-of-fold, all customers', '0.776', 'probabilities used in this dashboard', 'users', AQUA)

    st.write('')
    left, right = st.columns(2)
    dec = pd.qcut(cust['churn_prob'].rank(method='first'), 10, labels=range(1, 11)).rename('decile')
    d = cust.groupby(dec, observed=True).agg(observed=('churn', 'mean'), predicted=('churn_prob', 'mean')).reset_index()
    fig = go.Figure()
    fig.add_bar(x=d['decile'], y=d['observed'], marker_color=BLUE, name='observed churn rate',
                text=[f'{v:.0%}' for v in d['observed']], textposition='inside', insidetextanchor='start',
                textfont=dict(color='white', size=11),
                hovertemplate='decile %{x}<br>observed %{y:.1%}<extra></extra>')
    fig.add_scatter(x=d['decile'], y=d['predicted'], mode='lines+markers', marker=dict(size=8, color=INK),
                    line=dict(color=INK, width=2), name='mean predicted probability',
                    hovertemplate='decile %{x}<br>predicted %{y:.1%}<extra></extra>')
    fig.add_hline(y=cust['churn'].mean(), line_dash='dot', line_color=INK_3)
    fig.update_yaxes(tickformat='.0%', range=[0, 1.05])
    fig.update_xaxes(title='risk decile (1 = lowest predicted risk)', dtick=1)
    card_chart(left, style(fig, 'Churn rate by predicted risk decile', 'calibration: dots should sit on the bars'))

    fig = go.Figure()
    for lab, val, color in [('stayed', 0, BLUE), ('churned', 1, ORANGE)]:
        fig.add_histogram(x=cust.loc[cust['churn'] == val, 'churn_prob'], xbins=dict(start=0, end=1, size=1 / 30),
                          marker_color=color, opacity=0.55, name=f'{lab} (n = {(cust["churn"] == val).sum():,})')
    fig.update_layout(barmode='overlay')
    fig.update_xaxes(title='predicted churn probability (out-of-fold)', range=[0, 1])
    fig.update_yaxes(title='customers')
    card_chart(right, style(fig, 'Predicted risk by actual outcome', 'discrimination: the two groups should separate'))

# =====================================================================
if page == 'Customer value':
    section('Model validation on the 90-day holdout')
    a, b = st.columns(2)
    a.markdown('<div class=\"subhead\">BG/NBD · number of purchases</div>', unsafe_allow_html=True)
    a.dataframe(pd.DataFrame({
        'model': ['BG/NBD', 'BG/NBD × seasonal factor 1.234', 'naive past rate'],
        'error on total': ['−24.0%', '−6.2%', '−16.8%'],
        'RMSE': [1.206, 1.126, 1.265],
        'correlation': [0.810, 0.810, 0.753]}), hide_index=True, width='stretch')
    b.markdown('<div class=\"subhead\">Gamma-Gamma · spend per purchase day</div>', unsafe_allow_html=True)
    b.dataframe(pd.DataFrame({
        'repeat purchases': ['1', '2–3', '4–7', '8+'],
        'Gamma-Gamma error': ['+0.7%', '−3.6%', '−9.9%', '−16.7%'],
        'raw historical mean error': ['−12.5%', '−7.2%', '−7.7%', '−15.9%']}), hide_index=True, width='stretch')
    st.markdown('<span class="note">Seasonal factor estimated on a fixed cohort over Sep–Dec 2010 (calibration data only). '
                'Frequency–spend correlation: Pearson 0.14, Spearman 0.27.</span>', unsafe_allow_html=True)

    st.write('')
    left, right = st.columns(2)
    fig = go.Figure()
    for col, color, name, pos in [('clv_12m', BLUE, '12-month margin CLV', 'top left'),
                                  ('margin_at_risk', ORANGE, 'margin at risk', 'bottom right')]:
        v = np.sort(cust[col].values)[::-1]
        x = np.arange(1, len(v) + 1) / len(v) * 100
        y = np.cumsum(v) / v.sum() * 100
        fig.add_scatter(x=x, y=y, mode='lines', line=dict(color=color, width=2.5), name=name,
                        hovertemplate='top %{x:.0f}% of customers<br>%{y:.0f}% of the total<extra></extra>')
        k = int(0.2 * len(v)) - 1
        fig.add_scatter(x=[20], y=[y[k]], mode='markers+text', marker=dict(size=9, color=color, line=dict(color=SURFACE, width=2)),
                        text=[f' top 20%: {y[k]:.0f}% '], textposition=pos, textfont=dict(color=color),
                        showlegend=False, hoverinfo='skip')
    fig.add_scatter(x=[0, 100], y=[0, 100], mode='lines', line=dict(color=INK_3, dash='dot', width=1), showlegend=False,
                    hoverinfo='skip')
    fig.update_xaxes(title='customers ranked from highest to lowest (%)', range=[0, 100])
    fig.update_yaxes(title='cumulative share (%)', range=[0, 101])
    card_chart(left, style(fig, 'Concentration of value and risk', 'Pareto curves'))

    fig = go.Figure()
    for s_name in SEG_ORDER:
        m = cust['segment'] == s_name
        color = SEG_COLOR[s_name]
        fig.add_scatter(x=cust.loc[m, 'churn_prob'], y=cust.loc[m, 'clv_12m'].clip(lower=1), mode='markers',
                        marker=dict(size=5, color=color, opacity=0.55), name=s_name,
                        customdata=np.c_[cust.index[m], cust.loc[m, 'margin_at_risk']],
                        hovertemplate='customer %{customdata[0]}<br>P(churn) %{x:.2f}<br>CLV £%{y:,.0f}'
                                      '<br>margin at risk £%{customdata[1]:,.0f}<extra></extra>')
    fig.update_yaxes(type='log', title='12-month margin CLV (log)', tickprefix='£')
    fig.update_xaxes(title='predicted churn probability', range=[0, 1])
    card_chart(right, style(fig, 'Churn risk × CLV', 'each dot is a customer'))

    section('Largest margins at risk')
    top = cust.sort_values('margin_at_risk', ascending=False).head(15)
    show = pd.DataFrame({'customer': top.index, 'segment': top['segment'], 'P(churn)': top['churn_prob'].round(2),
                         'P(alive), BG/NBD': top['p_alive'].round(2), '12-month CLV': top['clv_12m'].round(0),
                         'margin at risk': top['margin_at_risk'].round(0), 'country': top['country']})
    st.dataframe(show, hide_index=True, width='stretch', height=36 * (len(show) + 1) + 3,
                 column_config={'12-month CLV': st.column_config.NumberColumn(format='£%d'),
                                'margin at risk': st.column_config.NumberColumn(format='£%d')})

# =====================================================================
if page == 'Targeting simulator':
    st.markdown('<span class="note">Rule: contact a customer if P(churn) × share of churners saved × 12-month CLV > cost per contact. '
                'The share saved and the cost are assumptions: change them to see how the decision moves.</span>',
                unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    success = s1.slider('Share of churners saved by a contact', 0.05, 0.50, 0.20, 0.05, format='%.2f')
    cost = s2.slider('Cost per contact (£)', 1, 100, 10, 1)
    budget = s3.number_input('Maximum contacts (budget)', 0, len(cust), len(cust), 50)
    segs = s4.multiselect('Segments', SEG_ORDER, SEG_ORDER)

    if not segs:
        st.info('Select at least one segment.')
        st.stop()
    pool = cust[cust['segment'].isin(segs)].copy()
    pool['gain'] = pool['churn_prob'] * success * pool['clv_12m']
    pool = pool.sort_values('gain', ascending=False)
    pool['net'] = pool['gain'] - cost
    chosen = pool[pool['net'] > 0].head(int(budget))

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, 'Customers to contact', f'{len(chosen):,}', f'{len(chosen) / max(len(pool), 1):.0%} of the selected segments',
        'target', BLUE, meter(len(chosen) / max(len(pool), 1), BLUE))
    kpi(k2, 'Campaign cost', gbp(len(chosen) * cost), f'£{cost} per contact', 'wallet', ORANGE)
    kpi(k3, 'Expected margin saved', gbp(chosen['gain'].sum()), '12 months', 'coins', AQUA)
    kpi(k4, 'Expected net gain', gbp(chosen['net'].sum()), f'break-even margin at risk: £{cost / success:,.0f}', 'gain', VIOLET)

    st.write('')
    left, right = st.columns([1.3, 1])
    cum = pool['net'].cumsum().values
    x = np.arange(1, len(pool) + 1)
    fig = go.Figure()
    fig.add_scatter(x=x, y=cum, mode='lines', line=dict(color=BLUE, width=2.5), name='ranked by P(churn) × CLV',
                    hovertemplate='%{x:,} contacts<br>net gain £%{y:,.0f}<extra></extra>')
    alt = pool.sort_values('churn_prob', ascending=False)['net'].cumsum().values
    fig.add_scatter(x=x, y=alt, mode='lines', line=dict(color=GREY, width=2), name='ranked by churn probability only',
                    hovertemplate='%{x:,} contacts<br>net gain £%{y:,.0f}<extra></extra>')
    if len(chosen):
        fig.add_vline(x=len(chosen), line_dash='dot', line_color=INK_3)
        fig.add_scatter(x=[len(chosen)], y=[cum[len(chosen) - 1]], mode='markers', marker=dict(size=10, color=BLUE,
                        line=dict(color=SURFACE, width=2)), showlegend=False, hoverinfo='skip')
    fig.add_hline(y=0, line_color=INK_3, line_width=1)
    fig.update_xaxes(title='customers contacted (best-ranked first)')
    fig.update_yaxes(title='cumulative expected net gain', tickprefix='£', tickformat=',.0f')
    card_chart(left, style(fig, 'Cumulative net gain', 'dotted line: current selection'))

    mix = chosen['segment'].value_counts().reindex(SEG_ORDER).fillna(0)
    fig = go.Figure(go.Bar(x=mix.values, y=mix.index, orientation='h', marker_color=BLUE,
                           text=[f'{int(v):,}' for v in mix.values], textposition='outside', cliponaxis=False,
                           hovertemplate='%{y}: %{x:,} customers<extra></extra>'))
    fig.update_xaxes(range=[0, max(mix.max(), 1) * 1.18])
    fig.update_yaxes(autorange='reversed', showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, title='customers contacted')
    card_chart(right, style(fig, 'Who gets contacted', 'by segment'))

    out = chosen[['segment', 'churn_prob', 'clv_12m', 'margin_at_risk', 'gain', 'net', 'country']].round(2)
    st.download_button('Download the contact list (CSV)', out.to_csv().encode(), 'contact_list.csv', 'text/csv')

# =====================================================================
if page == 'Customer lookup':
    order = cust.sort_values('margin_at_risk', ascending=False).index
    cid = st.selectbox('Customer ID (sorted by margin at risk)', order)
    r = cust.loc[cid]
    c1, c2, c3 = st.columns(3)
    kpi(c1, 'Segment', r['segment'], SEG_ACTION[r['segment']], 'person', SEG_COLOR[r['segment']])
    kpi(c2, 'P(churn)', f"{r['churn_prob']:.2f}", 'logistic model, out-of-fold', 'trend', ORANGE, meter(r['churn_prob'], ORANGE))
    kpi(c3, 'P(alive)', f"{r['p_alive']:.2f}", 'BG/NBD', 'heart', AQUA, meter(r['p_alive'], AQUA))
    st.write('')
    c4, c5 = st.columns(2)
    kpi(c4, '12-month CLV', gbp(r['clv_12m']), f"margin at risk {gbp(r['margin_at_risk'])}", 'coins', BLUE)
    kpi(c5, 'Outcome', 'churned' if r['churn'] == 1 else 'stayed', 'observed in the 90-day holdout', 'flag', VIOLET)

    st.write('')
    h = cm[cm['Customer ID'] == cid].set_index('month')['Revenue']
    months = pd.date_range(monthly['month'].min(), monthly['month'].max(), freq='MS')
    h = h.reindex(months, fill_value=0)
    fig = go.Figure()
    fig.add_vrect(x0=CUTOFF, x1=months.max() + pd.offsets.MonthEnd(0), fillcolor=GRID, opacity=0.6, line_width=0, layer='below')
    fig.add_bar(x=h.index, y=h.values, marker_color=BLUE, hovertemplate='%{x|%b %Y}<br>£%{y:,.0f}<extra></extra>')
    fig.update_yaxes(tickprefix='£', tickformat=',.0f')
    card_chart(st, style(fig, f'Monthly revenue · customer {cid}', 'shaded: holdout period after the cutoff', 320))
    st.markdown(f"<span class='note'>{r['country']} · first purchase {r['first_purchase']:%d %b %Y} · last purchase "
                f"{r['last_purchase']:%d %b %Y} · {int(r['purchase_days'])} purchase days · total revenue {gbp(r['total_revenue'])}</span>",
                unsafe_allow_html=True)

st.markdown('<div class="foot"><span class="note">Sources: notebooks 04–07 of this repository. Assumptions: 30% margin, 1% monthly discount rate; '
            'success rate and contact cost set in the simulator. Expected gains are not causal estimates: '
            'measuring the effect of a contact requires a randomised test.</span></div>', unsafe_allow_html=True)

"""The soft poster look: cream paper, rose headings, pink, sage and lilac."""
import base64

import streamlit as st

CSS = """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 560px; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
.notice { background:#FADDB6; border-radius:8px; text-align:center; font-size:.8rem; padding:6px 12px; }
.poster-title { color:#B8324C; font-weight:900; font-size:clamp(2.1rem, 11vw, 3rem); line-height:1.1;
  text-align:center; letter-spacing:1px; text-transform:uppercase;
  -webkit-text-stroke:8px #fff; paint-order:stroke fill; margin:.3rem 0 .4rem; }
.ribbon { display:table; margin:0 auto .4rem; background:#FADDB6; padding:8px 28px; font-weight:600;
  text-align:center; clip-path:polygon(0 0,100% 0,calc(100% - 12px) 50%,100% 100%,0 100%,12px 50%); }
.drop { display:block; margin:0 auto; }

.panel, [class*="st-key-panel_"] { position:relative; background:#fff; border:1.5px solid #EFB0BB;
  border-radius:18px; padding:28px 16px 16px; margin-top:15px; margin-bottom:6px; }
.panel-label { position:absolute; top:-15px; left:50%; transform:translateX(-50%); white-space:nowrap;
  background:#D85C70; color:#fff; border-radius:8px; padding:4px 18px; font-weight:800;
  letter-spacing:.5px; text-transform:uppercase; font-size:.9rem; }
.panel ul { margin:0; padding-left:1.1rem; }
.panel li::marker { content:"\\2665  "; color:#D85C70; }
.panel.sage { background:#F4F6E4; border-color:#D5E0A6; }
.panel.sage .panel-label { background:#D5E0A6; color:#4C5A1E; }
.panel.lilac { background:#F6EBF7; border-color:#9A64A8; }
.panel.lilac .panel-label { background:#9A64A8; }
.panel.lilac li::marker { color:#9A64A8; }
.panel.pink { background:#FBE0E3; }
.panel.help { border-color:#B8324C; text-align:center; }
.panel.help .panel-label { background:#B8324C; }

.steps { display:grid; grid-template-columns:36px 1fr; gap:10px 12px; align-items:start; }
.steps b.n { background:#FBE0E3; color:#B8324C; border-radius:50%; width:36px; height:36px;
  display:flex; align-items:center; justify-content:center; }
.chips { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.chips div { background:#fff; border-radius:14px; padding:10px; text-align:center; }
.cells { display:grid; grid-template-columns:1fr 1fr; gap:16px; text-align:center; }
.cells span { display:inline-block; border-radius:20px; padding:3px 10px; font-weight:800; }
.banner { background:#FBE0E3; border-radius:16px; padding:14px; text-align:center; margin-top:8px; }
.banner b { color:#B8324C; font-size:1.15rem; font-weight:900; }
/* A flat card with a coloured edge, so it does not look like one of the buttons. */
.verdict { border-left:8px solid; border-radius:4px; padding:12px 16px; margin-bottom:10px;
  font-size:1.5rem; font-weight:800; line-height:1.25; }
.verdict span { display:block; color:#3A2A27; font-size:.75rem; font-weight:600;
  letter-spacing:1px; text-transform:uppercase; margin-bottom:2px; }
.verdict small { display:block; color:#3A2A27; font-size:1rem; font-weight:500; margin-top:6px; }

.stButton button { border-radius:999px; min-height:48px; font-weight:700; }
.stButton button p { font-weight:700; font-size:1rem; }
</style>
"""

VERDICT_COLOURS = {"normal": "#1B6E3C", "unsure": "#6B4E8C", "lab": "#8A5300", "urgent": "#A11D1D"}


def _image(svg, attributes):
    # st.html removes inline SVG, so drawings go in as images.
    data = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" alt="" {attributes}>'


def drop(size=90):
    """The blood drop mascot."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 100">
<path d="M40 2C49.6 22 78.4 45 78.4 66C78.4 86 61.6 98 40 98C18.4 98 1.6 86 1.6 66C1.6 45 30.4 22 40 2Z"
 fill="#D4474F" stroke="#8E2433" stroke-width="2.8"/>
<ellipse cx="21" cy="50" rx="5" ry="8.5" fill="#fff" opacity=".45"/>
<circle cx="26.4" cy="66" r="4.4" fill="#3A2A27"/><circle cx="53.6" cy="66" r="4.4" fill="#3A2A27"/>
<ellipse cx="16.8" cy="74" rx="5.6" ry="2.7" fill="#F59AA2"/>
<ellipse cx="63.2" cy="74" rx="5.6" ry="2.7" fill="#F59AA2"/>
<path d="M33.6 74Q40 82 46.4 74" fill="none" stroke="#3A2A27" stroke-width="2.8" stroke-linecap="round"/>
</svg>"""
    return _image(svg, f'class="drop" width="{size * 0.8:.0f}" height="{size}"')


def blood_cells(anaemic):
    normal = [(24, 24), (68, 18), (112, 27), (148, 18), (39, 55), (88, 52), (134, 58),
              (17, 83), (65, 82), (110, 83), (153, 82)]
    few = [(27, 25), (85, 19, 1), (141, 27), (56, 58, 1), (105, 55), (31, 83), (136, 80, 1)]
    cells = ""
    for x, y, *pale in (few if anaemic else normal):
        outer, inner = ("#F3C9BE", "#FDEFEA") if pale else ("#CE4148", "#A52E37")
        cells += (f'<circle cx="{x}" cy="{y}" r="15" fill="{outer}"/>'
                  f'<circle cx="{x}" cy="{y}" r="7" fill="{inner}"/>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 170 100">{cells}</svg>'
    return _image(svg, 'width="100%"')


def style():
    st.html(CSS)


def notice(text):
    st.html(f'<div class="notice">{text}</div>')


def heading(title, ribbon=None, mascot=None):
    top = drop(mascot) if mascot else ""
    under = f'<div class="ribbon">{ribbon}</div>' if ribbon else ""
    st.html(f'{top}<div class="poster-title">{title}</div>{under}')


def panel(label, body, tone=""):
    st.html(f'<div class="panel {tone}"><div class="panel-label">{label}</div>{body}</div>')


def panel_label(label):
    """Label for a st.container(key="panel_...") that holds widgets."""
    st.html(f'<div class="panel-label">{label}</div>')


def bullets(items):
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def banner():
    st.html('<div class="banner">Notice the signs and get checked.<br><b>YOUR HEALTH MATTERS!</b></div>')


def swatch(rgb, label):
    return (f'<div style="display:inline-block;text-align:center;margin-right:12px">'
            f'<div style="width:64px;height:32px;border-radius:8px;'
            f'background:rgb{tuple(rgb)};border:1px solid #0003"></div>'
            f'<small>{label}</small></div>')


def verdict(advice, title, detail=""):
    # st.markdown, not st.html: the result stays readable to the tests.
    more = f"<small>{detail}</small>" if detail else ""
    tone = VERDICT_COLOURS[advice]
    st.markdown(f'<div class="verdict" style="border-color:{tone};color:{tone};background:{tone}14">'
                f'<span>Result</span>{title}{more}</div>', unsafe_allow_html=True)

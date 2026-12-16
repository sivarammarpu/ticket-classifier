"""Small pieces of layout that Streamlit does not have."""
import html as _html

import streamlit as st

ME = "https://github.com/sivarammarpu"
BASE = """
#MainMenu, [data-testid="stStatusWidget"], [data-testid="stHeaderActionElements"]{display:none}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:%s;padding:3.6rem 1.4rem 2rem}
h1{font-size:clamp(2.3rem,5vw,3.9rem)!important;line-height:1.02!important;letter-spacing:-.03em;text-wrap:balance;padding:0!important}
h2,h3{letter-spacing:-.02em;text-wrap:balance}
.lead{font-size:1.16rem;line-height:1.5;max-width:60ch;opacity:.82;margin:.9rem 0 1.4rem}
.foot{display:flex;flex-wrap:wrap;gap:.4rem 1.6rem;justify-content:space-between;margin-top:4rem;padding-top:1rem;border-top:1px solid color-mix(in srgb,currentColor 18%%,transparent);font-size:.94rem}
.foot a{color:inherit}
:focus-visible:not(textarea):not(input){outline:2px solid currentColor;outline-offset:2px}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""


def esc(text):
    out = _html.escape(str(text), quote=True)
    for mark in "$*_`[]~\\":
        out = out.replace(mark, f"&#{ord(mark)};")
    return out


def html(markup):
    st.markdown("\n".join(s.strip() for s in markup.splitlines() if s.strip()), unsafe_allow_html=True)


def style(css="", width="1080px"):
    html(f"<style>{BASE % width}{css}</style>")


def footer(repo, note=""):
    html(f'<div class="foot"><span>Built by <a href="{ME}" target="_blank" rel="noopener">Sivaram Marpu</a></span>'
         f'<span>{note}</span><a href="{ME}/{repo}" target="_blank" rel="noopener">Source code</a></div>')

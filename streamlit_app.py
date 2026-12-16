"""Sorts service desk tickets into the right team.  Run:  streamlit run streamlit_app.py"""
import io

import numpy as np
import pandas as pd
import streamlit as st

from engine import desk
from engine.look import esc, footer, html, style

st.set_page_config(page_title="Front Desk", page_icon="🎫", layout="wide")
COLORS = ["#ffd84d", "#9fd4ff", "#d9d4c7", "#b6ee8f", "#ffb3d1", "#c9b6ff", "#ffb37a"]
style("""
[data-testid="stAppViewContainer"],.stApp{background:#d3f24a}
.block-container{background:#fff;border-radius:1.8rem;margin:clamp(.6rem,3vw,2.6rem) auto!important;padding:clamp(1.2rem,4vw,3rem)!important;width:calc(100% - clamp(1.2rem,5vw,4rem))!important}
h1,h2,h3{font-weight:800!important} h1{font-size:clamp(2.6rem,6.6vw,5.2rem)!important;font-weight:900!important;letter-spacing:-.05em!important;line-height:.95!important}
.hero{display:grid;grid-template-columns:1.2fr 1fr;gap:clamp(1.4rem,4vw,3rem);align-items:center;margin-bottom:1.6rem} .hero p{font-size:1.15rem;line-height:1.5;max-width:44ch;margin:1.2rem 0 0}
.pile{position:relative;height:270px} .pile div{position:absolute;width:74%;border-radius:1.1rem;padding:1rem 1.15rem;border:2px solid #14120f;font-size:1.02rem;line-height:1.35} .pile b{display:block;font-size:.95rem;margin-bottom:.15rem}
.board{display:grid;grid-template-columns:repeat(auto-fill,minmax(225px,1fr));gap:1rem;align-items:start;margin:1rem 0 1.4rem} .col{border-radius:1.2rem;padding:.9rem} .col .h{margin:0 0 .6rem!important;padding:0;font-size:1.06rem;font-weight:800;display:flex;justify-content:space-between} .tk{background:#fff;border-radius:.8rem;padding:.7rem .8rem;margin-top:.55rem;font-size:.98rem;line-height:1.4;overflow-wrap:anywhere} .tk small{display:block;margin-top:.35rem;font-size:.9rem;opacity:.78}
.one{border-radius:1.2rem;padding:1.2rem 1.4rem;margin:.4rem 0 1rem} .one b{display:block;font-size:clamp(1.7rem,4vw,2.5rem);font-weight:900;letter-spacing:-.03em;line-height:1.1}
.say{font-size:1.2rem;line-height:1.9} .say mark{background:linear-gradient(transparent 12%,var(--c) 12% 88%,transparent 88%);padding:0 .2rem;color:inherit}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:1rem;margin:.8rem 0 1.4rem} .tile{border-radius:1.2rem;padding:1.1rem 1.3rem;background:#f2f2ef} .tile b{display:block;font-size:2.3rem;font-weight:900;letter-spacing:-.04em;line-height:1.1} .tile.k{background:#14120f;color:#fff}
@media(max-width:760px){.hero{grid-template-columns:1fr}.pile{height:285px}}
""", "1180px")
R = desk.report()
SAMPLE = ["Outlook does not open since this morning, it only shows an error", "La impresora del segundo piso no imprime y la luz roja parpadea", "Please give Maria access to the finance shared folder", "Preciso instalar o Adobe Reader no meu computador",
          "New employee starts Monday, please create a user account", "Skype funciona mas não consigo ouvir ninguém na reunião", "My laptop is very slow and the battery dies in ten minutes", "Zugriff auf den Ordner Vertrieb für Herrn Klein", "The server room alarm is ringing",
          "Update the antivirus on my PC, it says the licence has expired"]


@st.cache_data(show_spinner=False, max_entries=20)
def sort(texts):
    return desk.chances(list(texts))


html('<div class="hero"><div><h1>Every ticket to the right desk</h1><p>Front Desk reads a support ticket and picks the team. It learned from real tickets in English, Spanish, Portuguese and German, and it hands over to a person when it is not sure.</p></div>'
     f'<div class="pile" aria-hidden="true"><div style="background:{COLORS[4]};top:0;left:0;transform:rotate(-3deg)"><b>Email and Office</b>Outlook does not open since this morning</div><div style="background:{COLORS[1]};top:84px;right:0;transform:rotate(2deg)"><b>Devices and printers</b>La impresora del segundo piso no imprime</div><div style="background:{COLORS[3]};top:176px;left:5%;transform:rotate(-1deg)"><b>Shared files</b>Please give Maria access to the finance folder</div></div></div>')
many, one, good = st.tabs(["Sort an inbox", "Look at one ticket", "How good is it"])
line = st.session_state.get("line", R["line"])

with many:
    a, b = st.columns([1.6, 1], gap="large")
    text = a.text_area("Tickets, one on each line", "\n".join(SAMPLE), height=260, max_chars=20000)
    f = b.file_uploader("Or a CSV with a column called text", type=["csv"])
    line = b.slider("Send by itself when at least this sure", .3, .95, R["line"], .01, format="%.2f", key="line", help="Other tickets go to a person. The default was 95% right on the training tickets that were held back.")
    tickets = [t.strip() for t in text.splitlines() if t.strip()][:200]
    if f:
        try:
            d = pd.read_csv(io.BytesIO(f.getvalue()))
            c = next((c for c in d if str(c).strip().lower() in ("text", "ticket", "description", "subject", "body")), None)
            if c is None:
                st.error("This file has no column called text.")
            else:
                tickets = [str(t) for t in d[c].dropna() if str(t).strip()][:200]
        except Exception:
            st.error("This file could not be read as a CSV.")
    if tickets:
        with st.spinner("Reading the tickets"):
            p = sort(tuple(tickets))
        k, sure = p.argmax(1), p.max(1)
        cols = []
        for i, (name, _) in enumerate(desk.DESKS):
            mine = [n for n in np.argsort(-sure) if k[n] == i and sure[n] >= line]
            if mine:
                cols.append(f'<div class="col" style="background:{COLORS[i]}"><div class="h"><span>{name}</span><span>{len(mine)}</span></div>' + "".join(f'<div class="tk">{esc(tickets[n][:220])}<small>{sure[n]:.0%} sure</small></div>' for n in mine[:30]) + "</div>")
        ask = [n for n in np.argsort(-sure) if sure[n] < line]
        if ask:
            cols.append(f'<div class="col" style="background:#14120f;color:#fff"><div class="h"><span>For a person</span><span>{len(ask)}</span></div>' + "".join(f'<div class="tk" style="color:#14120f">{esc(tickets[n][:220])}<small>Maybe {desk.DESKS[k[n]][0]}, {sure[n]:.0%} sure</small></div>' for n in ask[:30]) + "</div>")
        st.write(f"**{len(tickets) - len(ask)} of {len(tickets)}** sorted, {len(ask)} left for a person.")
        html(f'<div class="board">{"".join(cols)}</div>')
        out = pd.DataFrame({"text": tickets, "desk": [desk.DESKS[i][0] for i in k], "sure": sure.round(3), "send": np.where(sure >= line, "by itself", "ask a person")})
        st.download_button("Download the sorted list", out.to_csv(index=False).encode("utf-8-sig"), "tickets-sorted.csv", "text/csv", type="primary", icon=":material/download:", on_click="ignore")

with one:
    t = st.text_input("Ticket", "The printer on the second floor does not print since yesterday", max_chars=600)
    if t.strip():
        p = sort((t,))[0]
        i = int(p.argmax())
        html(f'<div class="one" style="background:{COLORS[i]}"><b>{desk.DESKS[i][0]}</b>{desk.DESKS[i][1]}. {p[i]:.0%} sure{"" if p[i] >= line else ", so a person should check"}.</div>')
        bits = desk.telling(t)
        if bits:
            top = max(max(v for _, v in bits), .02)
            html(f'<p class="say" style="--c:{COLORS[i]}">' + " ".join(f"<mark>{esc(w)}</mark>" if v > top * .35 else esc(w) for w, v in bits) + "</p>")
            st.caption("Marked words mattered most: without them the app would be less sure.")
        rest = [(desk.DESKS[j][0], p[j]) for j in np.argsort(-p)[1:4] if p[j] >= .03]
        if rest:
            st.write("It also considered " + ", ".join(f"{n} ({v:.0%})" for n, v in rest) + ".")

with good:
    e, au = R["exam"], R["auto"]
    html(f'<div class="tiles"><div class="tile k"><b>{e["deep"]["right"]:.0%}</b>of {R["test"]} unseen tickets went to the right desk</div><div class="tile"><b>{au["right"]:.0%}</b>right on the {au["sent"]:.0%} of tickets that it sends by itself</div><div class="tile"><b>{e["plain"]["right"]:.0%}</b>right with a classic word-counting model on the same tickets</div></div>')
    import altair as alt
    d = pd.DataFrame(R["curve"])
    st.subheader("Send fewer, be right more often")
    ch = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=60, filled=True, color="#14120f"), color="#14120f", strokeWidth=3).encode(
        x=alt.X("sent:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="Tickets sent without a person", tickCount=5, grid=False)), y=alt.Y("right:Q", scale=alt.Scale(domain=[.75, 1]), axis=alt.Axis(format="%", title="Of those, sent right", tickCount=5)),
        tooltip=[alt.Tooltip("line", title="At least this sure", format=".0%"), alt.Tooltip("sent", format=".0%", title="Sent"), alt.Tooltip("right", format=".0%", title="Right")])
    st.altair_chart(ch.properties(height=300), width="stretch")
    st.subheader("Where it goes wrong")
    T = np.array(R["table"])
    miss = sorted(((T[i, j], i, j) for i in range(7) for j in range(7) if i != j), reverse=True)[:4]
    st.write("The most common mix-ups in the test: " + "; ".join(f"{n} tickets for {desk.DESKS[i][0]} went to {desk.DESKS[j][0]}" for n, i, j in miss) + ". Accounts and General support overlap in the original labels too.")
    st.write(f"{R['given'] - R['test']} test tickets were word for word in the training set, so they were left out. With them the score would look better than it is.")
footer("ticket-classifier", "Real tickets from a company in Brazil, names removed")

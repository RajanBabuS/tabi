### Trip Outfit Planner — 1-hour prototype ###
### Photo of your packed clothes + trip days -> day-wise outfits matched to venue and weather ###

import base64
import html
import io
import json
import os
import re
import urllib.parse
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import anthropic
from anthropic import Anthropic
from PIL import Image, ImageOps

MODEL = "claude-sonnet-5-5"
st.set_page_config(page_title="Trip Outfit Planner", page_icon="🧳", layout="centered")

### ---------- AI helpers ---------- ###

def secret(name):
    ### Streamlit Cloud secrets first, then environment variables ###
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:
        return os.environ.get(name)


def get_client():
    key = secret("ANTHROPIC_API_KEY") or st.session_state.get("api_key")
    if not key:
        st.error("Add your Anthropic API key in the sidebar.")
        st.stop()
    return Anthropic(api_key=key)


def reply_text(resp):
    ### The model may return thinking blocks first; keep only the text blocks ###
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def parse_json(text):
    ### Pull the first JSON block out of the model reply ###
    match = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    return json.loads(match.group(1) if match else text)


def ask_model(content, max_tokens):
    ### One place for every AI call: friendly errors instead of a crash ###
    client = get_client()
    try:
        resp = client.messages.create(model=MODEL, max_tokens=max_tokens,
                                      messages=[{"role": "user", "content": content}])
    except anthropic.AuthenticationError:
        st.error("The API key was rejected. Check ANTHROPIC_API_KEY in the app's secrets.")
        st.stop()
    except anthropic.RateLimitError:
        st.error("Too many requests or no credit left. Check Billing in the Anthropic console, then retry.")
        st.stop()
    except (anthropic.APIConnectionError, anthropic.InternalServerError):
        st.error("The AI service is busy or unreachable. Wait a few seconds and click again.")
        st.stop()
    except anthropic.APIStatusError as e:
        st.error(f"The AI request failed ({e.status_code}). Try fewer or smaller photos.")
        st.stop()
    if resp.stop_reason == "max_tokens":
        st.error("The AI's answer was cut off. Try fewer photos or fewer trip days.")
        st.stop()
    try:
        data = parse_json(reply_text(resp))
    except (json.JSONDecodeError, TypeError):
        st.error("The AI's answer wasn't in the expected format. Click the button again.")
        st.stop()
    if not isinstance(data, dict):
        st.error("The AI's answer wasn't in the expected format. Click the button again.")
        st.stop()
    return data


def prep_image(f):
    ### Fix phone rotation, shrink to 1568px long edge, re-save as JPEG (stays under the 5 MB API limit, cuts cost) ###
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(f.getvalue())))
    img.thumbnail((1568, 1568))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


WARDROBE_PROMPT = """You are looking at photos of clothes a traveller has packed for a trip.
List every distinct clothing item, footwear and accessory you can see.
Return ONLY JSON in this shape:
{"items": [{"id": "T1", "type": "top|bottom|outer layer|footwear|accessory|dress",
 "description": "short, e.g. 'black slim track pants'", "colour": "...",
 "warmth": "light|medium|warm", "formality": "casual|smart-casual|formal"}]}
Use ids T1, T2... in order. Do not invent items you cannot see."""

PLANNER_PROMPT = """You are a practical travel stylist. Plan one outfit per day using ONLY the
traveller's packed items below (refer to them by id). Respect venue norms (e.g. temples:
covered shoulders and knees, shoes that slip off easily; onsen; fine dining), the weather
(layer for the min temp, plan for rain), and avoid repeating the same top on consecutive days.
If something important is missing (e.g. no warm hat for 2°C), list it as a gap — never assume
they will buy it otherwise.

Packed items:
{items}

Trip days with weather:
{days}

Traveller notes: {notes}

Return ONLY JSON:
{{"days": [{{"date": "YYYY-MM-DD", "headline": "4-6 word theme",
  "outfit": ["T3", "T7"], "layering": "one line on how to layer for the temps",
  "venue_tip": "one line, venue-specific", "carry": "what goes in the day bag"}}],
 "gaps": [{{"item": "e.g. beanie", "why": "one line", "search": "search phrase for a shop"}}],
 "packing_note": "one line"}}"""


def read_wardrobe(files):
    content = []
    for f in files:
        try:
            data = prep_image(f)
        except Exception:
            st.warning(f"Couldn't open {f.name}; skipped it.")
            continue
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                        "data": data}})
    if not content:
        st.error("None of the photos could be opened. Try JPG or PNG.")
        st.stop()
    content.append({"type": "text", "text": WARDROBE_PROMPT})
    items = ask_model(content, 8000).get("items") or []
    if not items:
        st.warning("No clothes found in the photos. Try a clearer photo, laid flat in good light.")
    return items


def plan_outfits(items, days, notes):
    prompt = PLANNER_PROMPT.format(items=json.dumps(items, indent=1),
                                   days=json.dumps(days, indent=1), notes=notes or "none")
    return ask_model(prompt, 12000)

### ---------- Weather (Open-Meteo, free, no key) ---------- ###

@st.cache_data(ttl=3600)
def geocode(city):
    r = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                     params={"name": city, "count": 1}, timeout=15).json()
    if not r.get("results"):
        return None
    g = r["results"][0]
    return g["latitude"], g["longitude"]


@st.cache_data(ttl=3600)
def weather_for(city, day_str):
    ### Forecast if within 16 days; otherwise same date last year as a rough guide ###
    try:
        loc = geocode(city)
    except requests.RequestException:
        return {"summary": "unavailable"}
    if not loc:
        return {"summary": "unknown (city not found)"}
    d = date.fromisoformat(day_str)
    daily = "temperature_2m_max,temperature_2m_min,precipitation_probability_max"
    if (d - date.today()).days <= 15 and d >= date.today():
        url, src, q = "https://api.open-meteo.com/v1/forecast", "forecast", d
    else:
        url, src = "https://archive-api.open-meteo.com/v1/archive", "last year's actuals"
        q = (d - timedelta(days=365)) if d >= date.today() else d
        daily = "temperature_2m_max,temperature_2m_min,precipitation_sum"
    try:
        r = requests.get(url, params={"latitude": loc[0], "longitude": loc[1], "daily": daily,
                         "start_date": q.isoformat(), "end_date": q.isoformat(),
                         "timezone": "auto"}, timeout=15).json()
    except (requests.RequestException, ValueError):
        return {"summary": "unavailable"}
    dd = r.get("daily", {})
    try:
        tmax, tmin = dd["temperature_2m_max"][0], dd["temperature_2m_min"][0]
        if "precipitation_probability_max" in dd:
            rain = f"{dd['precipitation_probability_max'][0]}% rain chance"
        else:
            rain = f"{dd['precipitation_sum'][0]} mm rain"
        return {"min_c": tmin, "max_c": tmax, "rain": rain, "source": src,
                "summary": f"{tmin:.0f}–{tmax:.0f}°C, {rain}"}
    except (KeyError, IndexError, TypeError):
        return {"summary": "unavailable"}

### ---------- Outfit card (HTML) — Japanese IC-card style ---------- ###

def render_card(plan, items, days, traveller):
    by_id = {str(i.get("id")): i for i in items}
    esc = html.escape
    cards = []
    for n, d in enumerate(plan.get("days", []), start=1):
        meta = next((x for x in days if x["date"] == d.get("date")), {})
        pieces = "".join(f"<li>{esc(str(by_id.get(str(i), {}).get('description', i)))}</li>"
                         for i in d.get("outfit", []))
        cards.append(f"""
        <section class="ic">
          <div class="band"></div>
          <div class="top">
            <span class="brand">旅 TABI</span>
            <span class="no">DAY {n:02d}</span>
          </div>
          <div class="chip"></div>
          <div class="hl">{esc(d.get('headline',''))}</div>
          <div class="meta">
            <span><i>日付</i>{esc(d.get('date',''))}</span>
            <span><i>場所</i>{esc(meta.get('city',''))}</span>
            <span><i>天気</i>{esc(meta.get('weather',{}).get('summary',''))}</span>
          </div>
          <div class="venues">{esc(meta.get('venues',''))}</div>
          <div class="lbl">服装 · OUTFIT</div>
          <ul>{pieces}</ul>
          <p><i>重ね着</i>{esc(d.get('layering',''))}</p>
          <p><i>ヒント</i>{esc(d.get('venue_tip',''))}</p>
          <p><i>持ち物</i>{esc(d.get('carry',''))}</p>
          <div class="foot">{esc(traveller)} 様</div>
        </section>""")
    gaps = ""
    if plan.get("gaps"):
        g_items = "".join(
            f"<li><b>{esc(g['item'])}</b> — {esc(g.get('why',''))} "
            f"<a href='https://www.myntra.com/{urllib.parse.quote(g.get('search', g['item']).replace(' ', '-'))}'"
            f" target='_blank'>find →</a></li>" for g in plan["gaps"])
        gaps = f"""<section class="ic charge"><div class="band"></div>
          <div class="top"><span class="brand">チャージ</span><span class="no">TOP UP</span></div>
          <div class="lbl">Missing from your bag</div><ul>{g_items}</ul></section>"""
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 /* ### Minimal palette: washi paper, sumi ink, IC-card green ### */
 :root{{--paper:#f4f1ea;--ink:#1d1d1b;--mute:#8a877f;--g1:#1f9d55;--g2:#a6d34b;--red:#c0392b}}
 body{{margin:0;padding:20px 14px;background:var(--paper);color:var(--ink);
   font-family:"Hiragino Sans","Noto Sans JP",-apple-system,Segoe UI,sans-serif}}
 .wrap{{max-width:420px;margin:auto}}
 header{{display:flex;align-items:baseline;gap:10px;margin-bottom:16px}}
 header h1{{font-size:22px;font-weight:600;margin:0;letter-spacing:2px}}
 header .seal{{width:10px;height:10px;border-radius:50%;background:var(--red)}}
 header span{{color:var(--mute);font-size:12px;margin-left:auto}}
 .ic{{position:relative;overflow:hidden;background:#fff;border-radius:16px;padding:18px 20px 14px 26px;
   margin-bottom:16px;box-shadow:0 1px 0 #e3dfd5,0 8px 20px rgba(0,0,0,.06)}}
 .band{{position:absolute;left:0;top:0;bottom:0;width:8px;background:linear-gradient(var(--g1),var(--g2))}}
 .top{{display:flex;justify-content:space-between;font-size:12px;letter-spacing:2px}}
 .brand{{font-weight:700}} .no{{color:var(--g1);font-weight:600}}
 .chip{{width:34px;height:26px;border-radius:5px;margin:14px 0 10px;
   background:linear-gradient(135deg,#e9d9a6,#c9b277);opacity:.85}}
 .hl{{font-size:19px;font-weight:600;margin-bottom:8px}}
 .meta{{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px}}
 i{{font-style:normal;color:var(--mute);font-size:11px;margin-right:6px}}
 .venues{{font-size:12px;color:var(--mute);margin:6px 0 10px}}
 .lbl{{font-size:11px;letter-spacing:2px;color:var(--g1);margin:8px 0 4px}}
 ul{{margin:0 0 8px 16px;padding:0;font-size:14px;line-height:1.5}}
 p{{margin:3px 0;font-size:13px;line-height:1.45}}
 .foot{{text-align:right;font-size:11px;color:var(--mute);margin-top:10px;border-top:1px dashed #e3dfd5;padding-top:8px}}
 .charge .band{{background:var(--red)}} .charge .no{{color:var(--red)}} a{{color:var(--red);text-decoration:none}}
 .note{{font-size:12px;color:var(--mute);text-align:center;margin-top:6px}}
</style></head><body><div class="wrap">
<header><div class="seal"></div><h1>旅 TABI</h1><span>from what's in your bag</span></header>
{''.join(cards)}{gaps}
<div class="note">{esc(plan.get('packing_note',''))}</div>
</div></body></html>"""

### ---------- UI ---------- ###

### Passcode gate so a shared link can't burn your API credit ###
passcode = secret("APP_PASSCODE")
if passcode and not st.session_state.get("unlocked"):
    st.title("🧳 Trip Outfit Planner")
    entered = st.text_input("Access code", type="password")
    if entered == passcode:
        st.session_state["unlocked"] = True
        st.rerun()
    elif entered:
        st.error("Wrong code.")
    st.stop()

with st.sidebar:
    if not secret("ANTHROPIC_API_KEY"):
        st.text_input("Anthropic API key", type="password", key="api_key",
                      help="Or set ANTHROPIC_API_KEY in secrets.")
    st.caption("Photos are sent to the AI model only to read the clothes; nothing is stored.")

st.title("🧳 Trip Outfit Planner")
st.write("Snap your packed clothes, add your trip days, get an outfit for every day.")

### Step 1: wardrobe ###
st.header("1 · Your packed clothes")
photos = st.file_uploader("Photos of your laid-out clothes (1–5)", type=["jpg", "jpeg", "png", "webp"],
                          accept_multiple_files=True)
if photos:
    st.image([p.getvalue() for p in photos], width=150)
    if st.button("Read my clothes", type="primary"):
        with st.spinner("Spotting items…"):
            st.session_state["items"] = read_wardrobe(photos[:5])
        ### Fresh read: forget edits made to the previous table ###
        st.session_state.pop("items_editor", None)

if "items" in st.session_state:
    st.caption("Fix anything the AI got wrong — add rows for items not in the photo.")
    edited = st.data_editor(pd.DataFrame(st.session_state["items"]), num_rows="dynamic",
                            key="items_editor")
    rows = [{k: ("" if pd.isna(v) else v) for k, v in row.items()}
            for row in edited.to_dict("records")
            if isinstance(row.get("description"), str) and row["description"].strip()]
    ### Rows you add by hand have no id; number them after the AI's ones so the planner can use them ###
    used = {str(r.get("id")) for r in rows if r.get("id")}
    n = 1
    for r in rows:
        if not r.get("id"):
            while f"T{n}" in used:
                n += 1
            r["id"] = f"T{n}"
            used.add(r["id"])
    st.session_state["confirmed_items"] = rows

### Step 2: trip days ###
st.header("2 · Your trip")
traveller = st.text_input("Traveller name", "Mithun")
sample = "\n".join([
    f"{(date.today() + timedelta(days=3)).isoformat()} | Tokyo | Senso-ji temple morning, Shibuya evening",
    f"{(date.today() + timedelta(days=4)).isoformat()} | Fujikawaguchiko | Lake Kawaguchi, Chureito Pagoda hike",
    f"{(date.today() + timedelta(days=5)).isoformat()} | Kyoto | Fushimi Inari, kimono rental, Gion dinner",
])
days_text = st.text_area("One day per line:  date | city | venues/activities", sample, height=130)
notes = st.text_input("Anything else? (style, no jeans, kids, etc.)", "")

### Step 3: plan ###
st.header("3 · Outfit card")
if st.button("Plan my outfits", type="primary",
             disabled="confirmed_items" not in st.session_state):
    days = []
    for line in days_text.strip().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            continue
        try:
            date.fromisoformat(parts[0])
        except ValueError:
            st.warning(f"Skipped line (date must be YYYY-MM-DD): {line}")
            continue
        days.append({"date": parts[0], "city": parts[1],
                     "venues": parts[2] if len(parts) > 2 else "",
                     "weather": weather_for(parts[1], parts[0])})
    if not days:
        st.error("Add at least one valid day.")
        st.stop()
    with st.spinner("Matching outfits to venues and weather…"):
        plan = plan_outfits(st.session_state["confirmed_items"], days, notes)
    st.session_state["card"] = render_card(plan, st.session_state["confirmed_items"], days, traveller)

if "card" in st.session_state:
    components.html(st.session_state["card"], height=900, scrolling=True)
    st.download_button("Download card (HTML)", st.session_state["card"],
                       file_name="trip_outfits.html", mime="text/html")

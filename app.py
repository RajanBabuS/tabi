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
 "description": "2-4 words, e.g. 'black track pants'", "colour": "plain colour name",
 "hex": "#rrggbb closest to the item's main colour",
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

In every text field, call items by their plain name (e.g. "grey jacket"), never by id.

Return ONLY JSON:
{{"days": [{{"date": "YYYY-MM-DD", "headline": "4-6 word theme",
  "outfit": ["T3", "T7"], "layering": "one line on how to layer for the temps",
  "venue_tip": "one line, venue-specific", "carry": "what goes in the day bag",
  "weather_note": "max 15 words: what the weather means for the day"}}],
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

### ---------- Outfit card (HTML) — minimal Japanese style: white, ink, red ---------- ###

NAMED_COLOURS = {
    "black": "#1d1d1b", "white": "#ffffff", "grey": "#8e8e8e", "gray": "#8e8e8e",
    "navy": "#1f2a44", "blue": "#2f5d9e", "light blue": "#9cc3e6", "red": "#c0392b",
    "maroon": "#6d1f2a", "green": "#2e7d4f", "olive": "#6b6b3a", "beige": "#d9c7a7",
    "cream": "#f2ead8", "brown": "#7a5236", "khaki": "#b8a77a", "yellow": "#e3b505",
    "orange": "#e07b39", "pink": "#e8a0b4", "purple": "#6a4c93",
}


def item_hex(item):
    ### Use the AI's hex if valid; otherwise map the colour name; otherwise neutral grey ###
    h = str(item.get("hex", "")).strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", h):
        return h
    name = str(item.get("colour", "")).lower()
    for key, val in sorted(NAMED_COLOURS.items(), key=lambda kv: -len(kv[0])):
        if key in name:
            return val
    return "#8e8e8e"


def tee_icon(hex_colour):
    ### Small T-shirt icon filled with the day's top colour; white outline keeps it visible on red ###
    return (f'<svg class="tee" viewBox="0 0 40 36" aria-hidden="true"><path d="M13 2 L4 7 L1 16 L8 18 '
            f'L8 34 L32 34 L32 18 L39 16 L36 7 L27 2 Q20 8 13 2 Z" fill="{hex_colour}" '
            f'stroke="#ffffff" stroke-width="1.8" stroke-linejoin="round"/></svg>')


def no_ids(text, by_id):
    ### Safety net: swap any stray "T7" in the AI's text for the item's name ###
    return re.sub(r"\bT\d+\b", lambda m: by_id.get(m.group(0), {}).get("description", m.group(0)),
                  str(text or ""))


WAVES = ("url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='40' height='20'%3E"
         "%3Cg fill='none' stroke='%23ffffff' stroke-opacity='.10' stroke-width='1'%3E"
         "%3Ccircle cx='20' cy='20' r='18'/%3E%3Ccircle cx='20' cy='20' r='12'/%3E%3Ccircle cx='20' cy='20' r='6'/%3E"
         "%3Ccircle cx='0' cy='10' r='18'/%3E%3Ccircle cx='40' cy='10' r='18'/%3E%3C/g%3E%3C/svg%3E\")")


def render_card(plan, items, days, traveller):
    by_id = {str(i.get("id")): i for i in items}
    esc = html.escape
    cards = []
    for n, d in enumerate(plan.get("days", []), start=1):
        meta = next((x for x in days if x["date"] == d.get("date")), {})
        outfit = [by_id[str(i)] for i in d.get("outfit", []) if str(i) in by_id]
        top = next((i for i in outfit if any(k in str(i.get("type", "")).lower() for k in ("top", "dress"))),
                   outfit[0] if outfit else {})
        pieces = "".join(f"<li>{esc(str(i.get('description', '')))}</li>" for i in outfit)
        wx = meta.get("weather", {}).get("summary", "")
        cards.append(f"""
        <section class="ic">
         <div class="face">
          <div class="top">
            <span class="brand">TABI</span>
            <span class="no">DAY {n:02d}</span>
          </div>
          {tee_icon(item_hex(top))}
          <div class="hl">{esc(no_ids(d.get('headline'), by_id))}</div>
          <div class="meta">
            <span><i>Date</i>{esc(d.get('date',''))}</span>
            <span><i>Place</i>{esc(meta.get('city',''))}</span>
          </div>
          <div class="venues">{esc(meta.get('venues',''))}</div>
         </div>
         <div class="body">
          <div class="lbl">OUTFIT</div>
          <ul>{pieces}</ul>
          <p><i>Layer</i>{esc(no_ids(d.get('layering'), by_id))}</p>
          <p><i>Tip</i>{esc(no_ids(d.get('venue_tip'), by_id))}</p>
          <p><i>Carry</i>{esc(no_ids(d.get('carry'), by_id))}</p>
          <div class="wx"><b>Weather</b> {esc(wx)}<br>{esc(no_ids(d.get('weather_note'), by_id))}</div>
          <div class="foot">{esc(traveller)}</div>
         </div>
        </section>""")
    gaps = ""
    if plan.get("gaps"):
        g_items = "".join(
            f"<li><b>{esc(str(g.get('item','')))}</b> — {esc(no_ids(g.get('why'), by_id))} "
            f"<a href='https://www.myntra.com/{urllib.parse.quote(str(g.get('search') or g.get('item','')).replace(' ', '-'))}'"
            f" target='_blank'>find →</a></li>" for g in plan["gaps"])
        gaps = f"""<section class="ic charge"><div class="face">
          <div class="top"><span class="brand">TOP UP</span><span class="no">MISSING</span></div></div>
          <div class="body"><div class="lbl">Not in your bag</div><ul>{g_items}</ul></div></section>"""
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 /* ### Palette: red card face on top, white body below, sumi ink for weather ### */
 :root{{--paper:#f5f3ef;--ink:#1d1d1b;--mute:#8a877f;--red:#b8322a;--red2:#8e1f19;--line:#e6e2da}}
 body{{margin:0;padding:20px 14px;background:var(--paper);color:var(--ink);
   font-family:-apple-system,Segoe UI,Roboto,Helvetica,sans-serif}}
 .wrap{{max-width:420px;margin:auto}}
 header{{display:flex;align-items:center;gap:10px;margin-bottom:16px}}
 header h1{{font-size:20px;font-weight:700;margin:0;letter-spacing:4px}}
 header .seal{{width:12px;height:12px;border-radius:50%;background:var(--red)}}
 header span{{color:var(--mute);font-size:12px;margin-left:auto}}
 .ic{{overflow:hidden;border-radius:18px;margin-bottom:16px;background:#fff;
   box-shadow:0 1px 0 var(--line),0 10px 24px rgba(0,0,0,.08)}}
 /* ### Red face: wave pattern, soft corner disc, white type ### */
 .face{{position:relative;overflow:hidden;padding:18px 20px 14px;color:#fff;
   background:{WAVES},linear-gradient(135deg,var(--red) 0%,var(--red2) 100%)}}
 .face::before{{content:"";position:absolute;right:-60px;top:-60px;width:170px;height:170px;border-radius:50%;
   background:rgba(255,255,255,.09)}}
 .face i{{color:rgba(255,255,255,.65)}}
 .top{{display:flex;justify-content:space-between;align-items:center;font-size:12px;letter-spacing:3px;position:relative}}
 .brand{{font-weight:700}} .no{{font-weight:700;background:#fff;color:var(--red2);padding:2px 8px;border-radius:10px}}
 .tee{{width:36px;height:32px;margin:12px 0 8px;display:block;position:relative}}
 .hl{{font-size:19px;font-weight:600;margin-bottom:6px}}
 .meta{{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12px}}
 .venues{{font-size:12px;color:rgba(255,255,255,.78);margin-top:6px}}
 /* ### White body ### */
 .body{{padding:12px 20px 12px}}
 i{{font-style:normal;color:var(--mute);font-size:10px;letter-spacing:1px;text-transform:uppercase;margin-right:6px}}
 .lbl{{font-size:10px;letter-spacing:3px;color:var(--red);font-weight:700;margin:4px 0 4px}}
 ul{{margin:0 0 8px 16px;padding:0;font-size:14px;line-height:1.5}}
 p{{margin:3px 0;font-size:13px;line-height:1.45}}
 .wx{{margin-top:10px;padding:8px 10px;border-radius:8px;background:var(--ink);color:#fff;font-size:12px;
   line-height:1.5;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}}
 .wx b{{color:#ff8a7a;font-weight:700;letter-spacing:1px;text-transform:uppercase;font-size:10px;margin-right:4px}}
 .foot{{text-align:right;font-size:11px;color:var(--mute);margin-top:10px;border-top:1px dashed var(--line);padding-top:8px}}
 .charge .face{{background:var(--ink)}} .charge .no{{color:var(--ink)}}
 a{{color:var(--red);text-decoration:none;font-weight:600}}
 .note{{font-size:12px;color:var(--mute);text-align:center;margin-top:6px}}
</style></head><body><div class="wrap">
<header><div class="seal"></div><h1>TABI</h1><span>from what's in your bag</span></header>
{''.join(cards)}{gaps}
<div class="note">{esc(no_ids(plan.get('packing_note'), by_id))}</div>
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

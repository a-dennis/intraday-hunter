"""
Intraday Hunter v5 - scoring + BTST + Early Bounce + Swing + Positional (NSE cash segment, Yahoo Finance data)

What changed from v2:
  * The old 5-stage strict funnel (a stock had to pass every stage) is gone.
  * Every stock now gets a score from 0 to 100 and the best ones are ranked.
    The list is never empty, even on a quiet day.
A sixth tab (Investing) scores good-quality companies for long-term buying in parts.
A seventh tab (Scalp Watch) uses 1-minute candles for very short scalp ideas. Practice only.
Kept as before: login, professional look, paper trading, journal, chart.
Everything is in this one file: replace app.py on GitHub and reboot the app.
"""
import os
import hmac
import time as _time
from datetime import datetime, time as dtime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
JOURNAL = "journal.csv"
BTST_JOURNAL = "btst_journal.csv"
COLS = ["id", "date", "time", "symbol", "side", "entry", "stop", "target", "qty", "status", "exit", "exit_time",
        "gross", "costs", "net", "r", "relvol", "rank", "setup", "note"]

# Liquid universe (roughly Nifty 200). If Yahoo does not know a symbol it is simply skipped.
# You can edit this list in the sidebar.
UNIVERSE = """RELIANCE TCS HDFCBANK ICICIBANK INFY BHARTIARTL ITC SBIN LT KOTAKBANK HINDUNILVR AXISBANK BAJFINANCE
ASIANPAINT MARUTI SUNPHARMA TITAN ULTRACEMCO NTPC ONGC POWERGRID TATASTEEL JSWSTEEL HCLTECH WIPRO TECHM ADANIPORTS
COALINDIA BAJAJFINSV NESTLEIND GRASIM HINDALCO CIPLA DRREDDY EICHERMOT BPCL HEROMOTOCO INDUSINDBK TATACONSUM APOLLOHOSP
SBILIFE HDFCLIFE BRITANNIA DIVISLAB SHRIRAMFIN TRENT BEL PNB BANKBARODA CANBK IOC GAIL VEDL DLF HAL RECLTD PFC SAIL NMDC
IDFCFIRSTB M&M BAJAJ-AUTO TATAMOTORS ADANIENT ADANIPOWER ADANIGREEN ADANIENSOL AMBUJACEM ACC SHREECEM DABUR GODREJCP
MARICO COLPAL PIDILITIND HAVELLS SIEMENS ABB CGPOWER POLYCAB DIXON VOLTAS CUMMINS BHEL BDL MAZDOCK COCHINSHIP
BHARATFORG MOTHERSON BOSCHLTD ASHOKLEY TVSMOTOR BALKRISIND MRF APOLLOTYRE SONACOMS UNOMINDA TIINDIA
JINDALSTEL JSWENERGY TATAPOWER NHPC SJVN IREDA TORNTPOWER NTPCGREEN OIL PETRONET IGL MGL GUJGASLTD HINDPETRO CHENNPETRO
LUPIN AUROPHARMA ZYDUSLIFE TORNTPHARM ALKEM MANKIND BIOCON GLENMARK LAURUSLABS MAXHEALTH FORTIS SYNGENE
PERSISTENT COFORGE MPHASIS LTIM OFSS KPITTECH TATAELXSI LTTS TATATECH CYIENT
AUBANK BANDHANBNK FEDERALBNK RBLBANK YESBANK IDBI UNIONBANK INDIANB BANKINDIA MAHABANK IOB
CHOLAFIN MUTHOOTFIN MANAPPURAM LICHSGFIN PNBHOUSING CANFINHOME SBICARD HDFCAMC ICICIGI ICICIPRULI LICI
JIOFIN BAJAJHFL ABCAPITAL M&MFIN POONAWALLA PAYTM POLICYBZR NAUKRI NYKAA ZOMATO ETERNAL SWIGGY DMART
JUBLFOOD DEVYANI VBL UNITDSPR UBL RADICO PGHH PATANJALI
INDIGO IRCTC IRFC RVNL RAILTEL CONCOR TITAGARH JSL NATIONALUM HINDZINC APLAPOLLO WELSPUNLIV
GMRAIRPORT LODHA OBEROIRLTY GODREJPROP PRESTIGE PHOENIXLTD BRIGADE
PAGEIND KALYANKJIL BATAINDIA RELAXO ABFRL CROMPTON WHIRLPOOL BLUESTARCO
UPL PIIND SRF DEEPAKNTR NAVINFLUOR TATACHEM COROMANDEL CHAMBLFERT GNFC
CESC ASTRAL SUPREMEIND DELHIVERY INDUSTOWER IDEA TATACOMM HFCL
IEX CDSL BSE MCX ANGELONE KFINTECH CAMS""".split()

st.set_page_config(page_title="Intraday Hunter", page_icon="🎯", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:3.5rem;max-width:1280px}
.hero{background:linear-gradient(120deg,#0b1f33,#15405f 55%,#1d6a7a);border-radius:18px;padding:22px 28px;color:#fff;margin-bottom:16px;
 box-shadow:0 6px 24px rgba(0,0,0,.18)}
.hero h1{margin:0;font-size:31px;color:#fff;letter-spacing:.3px}
.hero p{margin:5px 0 0;color:#cfe6f2;font-size:15px}
.kpi{border:1px solid rgba(128,128,128,.28);border-radius:14px;padding:12px 16px;background:rgba(128,128,128,.05)}
.kpi b{font-size:25px;display:block;line-height:1.2}.kpi span{font-size:12.5px;opacity:.7;letter-spacing:.3px}
.pick{border:1px solid rgba(128,128,128,.3);border-radius:16px;padding:14px 16px;margin-bottom:8px;background:rgba(128,128,128,.05)}
.pick.long{border-top:4px solid #14a44d}.pick.short{border-top:4px solid #e03131}
.pick h3{margin:0;font-size:21px}.pick .sub{font-size:12.5px;opacity:.7}
.pill{display:inline-block;border-radius:999px;padding:2px 11px;font-size:12px;font-weight:700;color:#fff;margin-left:6px}
.pill.long{background:#14a44d}.pill.short{background:#e03131}.pill.rank{background:#495a6e}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}
.grid div{background:rgba(128,128,128,.08);border-radius:10px;padding:6px 9px;font-size:12px}
.grid b{display:block;font-size:15px}
.chips span{display:inline-block;font-size:11.5px;border-radius:8px;padding:2px 7px;margin:2px 3px 0 0;background:rgba(20,164,77,.16);color:inherit}
.chips span.no{background:rgba(224,49,49,.16)}
.warn{border-left:4px solid #f08c00;background:rgba(240,140,0,.1);padding:10px 14px;border-radius:8px;font-size:14px;margin:8px 0}
.note{border-left:4px solid #1c7ed6;background:rgba(28,126,214,.08);padding:10px 14px;border-radius:8px;font-size:14px;margin:8px 0}
.pill.label{background:#1c7ed6}.pill.score{background:#14a44d}
.bar{height:7px;border-radius:5px;background:rgba(128,128,128,.2);margin:6px 0 2px}.bar i{display:block;height:7px;border-radius:5px;background:linear-gradient(90deg,#1d6a7a,#14a44d)}
.why{margin-top:8px;padding:8px 10px;border-radius:10px;background:rgba(28,126,214,.08);font-size:12.5px}.why .nw{margin-top:4px}.why .tg{background:rgba(240,140,0,.2);border-radius:6px;padding:0 5px;font-size:11px;font-style:normal}.why a{color:inherit}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- login gate (owner only)


def _gate():
    try:
        want_user, want_pw = str(st.secrets["APP_USER"]), str(st.secrets["APP_PASSWORD"])
    except Exception:
        st.error("Login is not set up, so the app is locked.")
        st.stop()
    if st.session_state.get("auth_ok"):
        return
    st.markdown('<div class="hero"><h1>Intraday Hunter</h1><p>Private. Please log in.</p></div>', unsafe_allow_html=True)
    if st.session_state.get("fails", 0) >= 5 and _time.time() < st.session_state.get("lock_until", 0):
        st.error("Too many tries. Wait a minute and try again.")
        st.stop()
    with st.form("login"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        ok = st.form_submit_button("Log in")
    if ok:
        good = hmac.compare_digest(u.strip().lower().encode(), want_user.lower().encode()) & \
            hmac.compare_digest(p.encode(), want_pw.encode())
        if good:
            st.session_state.auth_ok = True
            st.session_state.fails = 0
            st.rerun()
        st.session_state.fails = st.session_state.get("fails", 0) + 1
        if st.session_state.fails >= 5:
            st.session_state.lock_until = _time.time() + 60
        st.error("Wrong username or password.")
    st.stop()


_gate()

# ============================================================ data

def now_ist():
    return datetime.now(IST)

def clean(raw, t, many):
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            lv0 = raw.columns.get_level_values(0)
            if t in lv0:
                d = raw[t]
            elif "Close" in lv0 and not many:
                d = raw.droplevel(1, axis=1)
            else:
                return None
        else:
            d = raw
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()
        if d.empty:
            return None
        d.index = pd.to_datetime(d.index)
        d.index = d.index.tz_localize(IST) if d.index.tz is None else d.index.tz_convert(IST)
        return d
    except Exception:
        return None


CHUNK = 40  # download in small batches so Yahoo does not block us


@st.cache_data(ttl=90, show_spinner=False)
def fetch(symbols):
    """5-minute candles for about one month (enough for the 20-day high and normal volume).
    A failed batch or a bad symbol is skipped, never a crash."""
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tick = [s + ".NS" for s in part]
        try:
            raw = yf.download(tick, period="1mo", interval="5m", group_by="ticker",
                              auto_adjust=False, progress=False, threads=True)
        except Exception:
            continue
        for s, t in zip(part, tick):
            d = clean(raw, t, len(tick) > 1)
            if d is not None and len(d) > 20:
                out[s] = d
    return out


# ============================================================ scoring
def ramp(x, xs, ys):
    """Straight-line points between the anchors (below the first anchor = first value, above the last = last value)."""
    return float(np.interp(x, xs, ys))


def breakout_points(age):
    """Full 30 points if the breakout is within the last 5 candles, fewer as it gets older."""
    return ramp(age, [4, 12, 30], [30, 12, 0])


def score_stock(sym, d, P, side):
    """Score one stock for one side. side = +1 (buy) or -1 (sell).
    For the sell side we flip the prices (negate them) and reuse the buy logic, so
    'breakdown below low' is just 'breakout above high' on flipped prices."""
    d = d.copy()
    d["date"] = d.index.date
    days = sorted(d["date"].unique())
    if len(days) < 6:
        return None
    D = days[-1]
    prior_days = days[-21:-1]
    t = d[d["date"] == D]
    pr = d[d["date"].isin(prior_days)]
    if len(t) < 2 or pr.empty:
        return None
    prev = pr[pr["date"] == prior_days[-1]]
    pc = float(prev.Close.iloc[-1])
    ltp = float(t.Close.iloc[-1])
    if pc <= 0 or ltp <= 0:
        return None

    # --- Step 1: light filter (price range and enough volume to get in and out)
    daily_vol = pr.groupby("date").Volume.sum()
    avg_vol = float(daily_vol.mean())
    if not (P["pmin"] <= ltp <= P["pmax"]) or avg_vol < P["min_vol"]:
        return None

    s = side
    o, h, l, c = (s * t[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    if s == -1:
        o, h, l, c = o, -t.Low.to_numpy(float), -t.High.to_numpy(float), c  # flipped high = -low, flipped low = -high
    n = len(t)
    pct = (ltp / pc - 1) * 100 * s

    # --- Fast move (25): 1% = low, 2% = medium, 3%+ = full
    p_move = ramp(pct, [0, 1, 2, 3], [0, 8, 17, 25])

    # --- Volume surge (25): volume so far today vs the average for the SAME time of day
    cut = t.index[-1].time()
    same_time = pr[pr.index.time <= cut].groupby("date").Volume.sum()
    typical = float(same_time.mean()) if len(same_time) else 0.0
    vx = float(t.Volume.sum() / typical) if typical > 0 else 0.0
    p_vol = ramp(vx, [0, 1, 1.5, 2, 3], [0, 0, 8, 17, 25])

    # --- Fresh breakout (30): crossed today's high so far, yesterday's high or the 20-day high
    pdh = s * float(prev.High.max() if s == 1 else prev.Low.min())
    d20 = s * float(pr.High.max() if s == 1 else pr.Low.min())
    pcs = s * pc
    best = (0.0, None, None, None, 99)  # points, level, level name, candle index, age
    names = "high" if s == 1 else "low"
    static = [(d20, f"20-day {names}", 3), (pdh, f"Yesterday's {names}", 2)]
    for lvl, nm, prio in static:
        cross = None
        for j in range(n):
            before = pcs if j == 0 else c[j - 1]
            if c[j] > lvl and before <= lvl:
                cross = j
        if cross is not None and c[-1] > lvl:  # must still be holding above the level
            age = n - 1 - cross
            pts = breakout_points(age)
            if pts > best[0]:
                best = (pts, lvl, nm, cross, age)
    cross = None
    for j in range(3, n):  # today's high so far (ignore the very first candles, they are just noise)
        lvl_j = h[:j].max()
        if c[j] > lvl_j:
            cross = (j, lvl_j)
    if cross is not None and c[-1] >= cross[1]:
        j, lvl_j = cross
        age = n - 1 - j
        pts = breakout_points(age)
        if pts > best[0]:
            best = (pts, lvl_j, f"Day {names}", j, age)
    p_brk, lvl, lvl_name, jb, age = best

    # --- VWAP (10): above VWAP (buy side) or below VWAP (sell side)
    typ = (t.High + t.Low + t.Close) / 3
    cumv = t.Volume.cumsum().replace(0, np.nan)
    vwap = float((typ * t.Volume).cumsum().iloc[-1] / cumv.iloc[-1]) if cumv.iloc[-1] == cumv.iloc[-1] else ltp
    p_vwap = 10.0 if s * (ltp - vwap) > 0 else 0.0

    # --- Strong candle (10): closes near its high, good body, short upper wick
    rng = h[-1] - l[-1]
    if rng > 0:
        closepos = (c[-1] - l[-1]) / rng
        body = (c[-1] - o[-1]) / rng
        wick = (h[-1] - max(c[-1], o[-1])) / rng
        p_can = 5 * np.clip((closepos - 0.5) / 0.4, 0, 1) + 5 * np.clip(body / 0.5, 0, 1)
        if wick > 0.3:
            p_can *= 0.5
    else:
        p_can = 0.0

    total = p_move + p_vol + p_brk + p_vwap + p_can

    # --- Label
    if p_brk >= 24:
        label = "Fresh breakout" if s == 1 else "Fresh breakdown"
    elif p_move >= 17:
        label = "Fast mover"
    elif p_vol >= 17:
        label = "Volume surge"
    elif p_brk > 0:
        label = "Older breakout" if s == 1 else "Older breakdown"
    else:
        label = "Watchlist"

    # --- Step 4: simple trade plan (works on real prices, so convert back from flipped numbers)
    if lvl is None:  # no breakout: use today's high (buy) / low (sell) so far as the level
        lvl = h.max()
    lvl_real = s * lvl
    last_low_real = float(t.Low.iloc[-1]) if s == 1 else float(t.High.iloc[-1])
    entry = lvl_real * (1 + 0.001 * s)           # just above (buy) / below (sell) the level
    if s * (ltp - entry) > 0:
        entry = ltp                               # price has already moved past it: enter at the market
    below = lvl_real * (1 - 0.001 * s)            # just below (buy) / above (sell) the level
    stop = below
    if s * (last_low_real - entry) < 0 and s * (last_low_real - below) > 0:
        stop = last_low_real                      # last candle low is tighter than the level
    risk = abs(entry - stop)
    risk = max(risk, entry * 0.003)               # never plan a stop tighter than 0.3%
    stop = entry - s * risk
    target = entry + s * 2 * risk                 # risk : reward = 1 : 2
    qty = int(max(0, min(P["risk"] // risk, P["capital"] * P["lev"] // entry)))

    return {
        "Symbol": sym, "Side": "LONG" if s == 1 else "SHORT", "LTP": round(ltp, 2), "Chg %": round((ltp / pc - 1) * 100, 2),
        "VolX": round(vx, 2), "Score": round(float(total), 1), "Label": label,
        "Break time": t.index[jb].strftime("%H:%M") if jb is not None else "-",
        "Break level": f"{lvl_name} {lvl_real:.2f}" if lvl_name else "none yet",
        "Move": round(p_move, 1), "Volume": round(p_vol, 1), "Breakout": round(p_brk, 1),
        "VWAP": round(p_vwap, 1), "Candle": round(float(p_can), 1),
        "Entry": round(entry, 2), "Stop": round(stop, 2), "Target": round(target, 2), "Qty": qty,
        "Risk/sh": round(risk, 2), "_last": t.index[-1], "_age": age,
        "PrevClose": round(pc, 2), "PrevDate": prior_days[-1].strftime("%a %d %b"),
    }


def run_scan(data, P, both):
    """Score every stock. A bad stock is skipped, the scan continues."""
    rows, skipped = [], []
    for sym, d in data.items():
        try:
            cands = [score_stock(sym, d, P, 1)]
            if both:
                cands.append(score_stock(sym, d, P, -1))
            cands = [x for x in cands if x]
            if not cands:
                skipped.append(sym)
                continue
            rows.append(max(cands, key=lambda x: x["Score"]))
        except Exception:
            skipped.append(sym)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("Score", ascending=False).reset_index(drop=True)
    return df, skipped


# ============================================================ journal
def norm(df):
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[COLS].copy()
    for c in ("setup", "note", "status", "side", "symbol", "date", "time", "exit_time"):
        df[c] = df[c].fillna("").astype(str)
    for c in ("id", "entry", "stop", "target", "qty", "exit", "gross", "costs", "net", "r", "relvol", "rank"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_journal():
    if os.path.exists(JOURNAL):
        try:
            return norm(pd.read_csv(JOURNAL))
        except Exception:
            pass
    return norm(pd.DataFrame(columns=COLS))


def save_journal():
    try:
        st.session_state.journal.to_csv(JOURNAL, index=False)
    except Exception:
        pass


def add_trade(r, setup, note):
    j = st.session_state.journal
    nid = int(pd.to_numeric(j["id"], errors="coerce").max() + 1) if len(j) else 1
    last = r["_last"]
    new = {"id": nid, "date": last.strftime("%Y-%m-%d"), "time": last.strftime("%H:%M"), "symbol": r["Symbol"],
           "side": r["Side"], "entry": r["Entry"], "stop": r["Stop"], "target": r["Target"], "qty": r["Qty"],
           "status": "OPEN", "relvol": r["VolX"], "rank": r["Score"], "setup": setup, "note": note}
    st.session_state.journal = norm(pd.concat([j, pd.DataFrame([new])], ignore_index=True))
    save_journal()


def close_trade(i, price, status, when, cfg):
    j = st.session_state.journal
    r = j.loc[i]
    m = 1 if r.side == "LONG" else -1
    q = float(r.qty)
    gross = (price - r.entry) * q * m
    if str(r.get("setup", "")) == "Scalp":
        costs = scalp_charges(r.entry * q, price * q, cfg["flat"])["total"]
    else:
        costs = 2 * cfg["flat"] + cfg["pct"] / 100 * (r.entry + price) * q
    risk = abs(r.entry - r.stop) * q
    j.loc[i, ["status", "exit", "exit_time"]] = [status, round(price, 2), when]
    j.loc[i, "gross"] = round(gross, 2)
    j.loc[i, "costs"] = round(costs, 2)
    j.loc[i, "net"] = round(gross - costs, 2)
    j.loc[i, "r"] = round((gross - costs) / risk, 2) if risk > 0 else np.nan
    st.session_state.journal = j
    save_journal()


def check_open(data, cfg):
    j = st.session_state.journal
    done = 0
    for i in j.index[j.status == "OPEN"]:
        r = j.loc[i]
        d = data.get(r.symbol)
        if d is None:
            continue
        day = pd.Timestamp(r.date).date()
        dd = d[d.index.date == day]
        if dd.empty:
            continue
        sub = dd[dd.index > pd.Timestamp(f"{r.date} {r.time}", tz=IST)]
        hit = None
        for ts, c in sub.iterrows():
            if r.side == "LONG":
                if c.Low <= r.stop:
                    hit = (r.stop, "STOP", ts)
                elif c.High >= r.target:
                    hit = (r.target, "TARGET", ts)
            else:
                if c.High >= r.stop:
                    hit = (r.stop, "STOP", ts)
                elif c.Low <= r.target:
                    hit = (r.target, "TARGET", ts)
            if hit:
                break
        if not hit and (day < d.index[-1].date() or dd.index[-1].time() >= dtime(15, 10)):
            hit = (float(dd.Close.iloc[-1]), "EOD", dd.index[-1])
        if hit:
            close_trade(i, hit[0], hit[1], hit[2].strftime("%H:%M"), cfg)
            done += 1
    return done


# ============================================================ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    min_score = st.slider("Minimum score (Intraday)", 0, 100, 40, 5)
    both = st.radio("Side", ["Buy side only", "Buy and Sell side"], index=0) == "Buy and Sell side"
    risk_amt = st.number_input("Risk per trade (Rs)", 50, 100000, 500, 50)
    st.markdown("**BTST Scanner**")
    btst_min = st.slider("Minimum score (BTST)", 0, 100, 50, 5)
    brisk_amt = st.number_input("Risk per BTST trade (Rs)", 50, 100000, 500, 50)
    st.markdown("**Early Bounce**")
    eb_min = st.slider("Minimum score (Early Bounce)", 0, 100, 55, 5)
    eb_risk = st.number_input("Risk per Early Bounce trade (Rs)", 50, 100000, 500, 50)
    eb_every = st.selectbox("Early Bounce refresh every", ["1 minute", "2 minutes"], index=1)
    st.markdown("**Scalp Watch**")
    scalp_min = st.slider("Minimum score (Scalp)", 0, 100, 50, 5)
    scalp_risk = st.number_input("Risk per Scalp trade (Rs)", 50, 100000, 500, 50)
    scalp_every = st.selectbox("Scalp refresh every", ["1 minute", "2 minutes"], index=0)
    st.markdown("**Swing**")
    swing_min = st.slider("Minimum score (Swing)", 0, 100, 60, 5)
    swing_risk = st.number_input("Risk per Swing trade (Rs)", 50, 100000, 500, 50)
    st.markdown("**Positional**")
    pos_min = st.slider("Minimum score (Positional)", 0, 100, 65, 5)
    pos_risk = st.number_input("Risk per Positional trade (Rs)", 50, 100000, 500, 50)
    st.markdown("**Investing (long term)**")
    inv_min = st.slider("Minimum score (Investing)", 0, 100, 50, 5)
    auto = st.checkbox("Auto refresh during market hours", True)
    show_why = st.checkbox("Show news and move reason", True)
    every = st.selectbox("Refresh every", ["1 minute", "2 minutes"], index=1)
    if st.button("Refresh now", width="stretch"):
        st.cache_data.clear()
        st.rerun(scope="app")
    st.markdown("**Price screen**")
    ps_on = st.checkbox("Only show stocks priced under Rs 500", False, key="ps_on")
    ps_max = st.number_input("Maximum price (Rs)", 1.0, 100000.0, 500.0, 50.0, key="ps_max")
    ps_min = st.number_input("Minimum price (Rs)", 1.0, 100000.0, 50.0, 10.0, key="ps_min")
    with st.expander("Step 1 · Basic filter"):
        pmin = st.number_input("Price at least (Rs)", 1.0, 10000.0, 50.0, 10.0)
        pmax = st.number_input("Price at most (Rs)", 100.0, 100000.0, 5000.0, 100.0)
        min_vol = st.number_input("Average daily volume at least (shares)", 10000, 100000000, 500000, 50000)
        bmin_price = st.number_input("BTST: price at least (Rs)", 1.0, 10000.0, 100.0, 10.0)
        bmin_vol = st.number_input("BTST: average daily volume at least (shares)", 10000, 100000000, 1000000, 100000)
        wl = st.text_area("Stocks to scan (NSE symbols)", " ".join(UNIVERSE), height=120)
    with st.expander("Paper money"):
        capital = st.number_input("Paper capital (Rs)", 5000, 10000000, 100000, 5000)
        lev = st.number_input("Leverage (1 = none)", 1, 5, 1, 1)
        flat = st.number_input("Brokerage per order (Rs)", 0.0, 100.0, 20.0, 5.0)
        pct = st.number_input("Taxes and charges (% of turnover)", 0.0, 0.5, 0.04, 0.01)

if ps_on:
    pmin, pmax = ps_min, ps_max
    bmin_price = ps_min
P = dict(pmin=pmin, pmax=pmax, min_vol=min_vol, risk=risk_amt, capital=capital, lev=lev)
cfg = {"flat": flat, "pct": pct}
symbols = tuple(dict.fromkeys(s.strip().upper() for s in wl.replace("\n", " ").replace(",", " ").split() if s.strip()))
if "journal" not in st.session_state:
    st.session_state.journal = load_journal()

st.markdown("""<div class="hero"><h1>🎯 Intraday Hunter</h1>
<p>Every stock gets a score from 0 to 100. The best ones are always shown, even on a quiet day.</p></div>""",
            unsafe_allow_html=True)


def market_open():
    n = now_ist()
    return n.weekday() < 5 and dtime(9, 15) <= n.time() <= dtime(15, 30)


# ============================================================ page body (re-runs by itself during market hours)
def body():
    with st.expander("ℹ️ How it works", expanded=False):
        st.markdown("""
Each stock gets up to **100 points**:
- **Fast move (25):** how much it is up from yesterday's close. 1% = a little, 2% = medium, 3% or more = full.
- **Volume surge (25):** today's volume so far versus the normal volume at this same time of day. 1.5x = a little, 2x = medium, 3x or more = full.
- **Fresh breakout (30):** price just went above today's high so far, yesterday's high or the 20-day high. Full points if it happened in the last 5 candles (5 minutes each). Older breakouts get fewer points.
- **VWAP (10):** full points when price is above VWAP (below it on the sell side).
- **Strong candle (10):** the latest candle closes near its high with a good body and a short upper wick.

**Price screen (sidebar):** switch it on to scan only stocks priced between your minimum and maximum price (default Rs 50 to Rs 500). It works in both Intraday and BTST, and when it is on, BTST uses your minimum price instead of the fixed Rs 100.

Only a light filter is used (price Rs 50 to 5000 and enough volume). The top 10 by score are shown. If none reach your minimum score, the best 5 are shown anyway.
**Trade plan:** entry just above the breakout level, stop just below it (or the last candle low), target 2x the risk. Shares = your risk amount divided by the risk per share.
Data is from Yahoo Finance and can be a few minutes late, so check your broker screen before acting. This is a learning tool, not advice.
""")

    with st.spinner("Getting prices (first load takes a little while)..."):
        try:
            data = fetch(symbols)
        except Exception as e:
            data = {}
            st.error(f"Could not get prices: {e}")
    if not data:
        st.warning("No price data came back from Yahoo Finance. Press Refresh now in a minute.")
        return

    last_candle = max(d.index[-1] for d in data.values())
    lag = (now_ist() - last_candle).total_seconds() / 60
    live = lag <= 20
    df, skipped = run_scan(data, P, both)

    c = st.columns(4)
    for col, val, lab in zip(c, [len(data), len(df), int((df.Score >= min_score).sum()) if len(df) else 0,
                                 now_ist().strftime("%H:%M:%S")],
                             ["Stocks scanned", "Passed basic filter", f"Score {min_score}+", "Last updated (IST)"]):
        col.markdown(f'<div class="kpi"><b>{val}</b><span>{lab.upper()}</span></div>', unsafe_allow_html=True)
    st.caption(f"Latest candle: {last_candle.strftime('%d %b, %H:%M')} IST"
               + (" · auto refresh is on" if (auto and live and market_open()) else ""))
    if not live:
        st.markdown(f'<div class="note">The market looks closed (latest candle is {int(lag)} minutes old). You are looking at the '
                    f'last session as a review. Levels are not live.</div>', unsafe_allow_html=True)

    if ps_on:
        n_rng = sum(1 for d_ in data.values() if len(d_) and ps_min <= float(d_["Close"].iloc[-1]) <= ps_max)
        st.markdown(f"**Price screen ON: Rs {ps_min:,.0f} to Rs {ps_max:,.0f}, {n_rng} stocks in range**")

    tabs = st.tabs(["🏆 Top 10", "📋 All scores", "📈 Chart", "📒 Paper trades"])

    # -------------------------------------------------------- top 10
    with tabs[0]:
        if not len(df):
            st.info("No stocks match this price range. Try a higher maximum price or a lower minimum score." if ps_on else "No stock passed the basic filter. Try lowering the volume filter in the sidebar.")
        else:
            good = df[df.Score >= min_score].head(10)
            if len(good):
                top = good
            elif ps_on:
                top = df.head(0)
                st.info("No stocks match this price range. Try a higher maximum price or a lower minimum score.")
            else:
                top = df.head(5)
                st.markdown('<div class="warn">Quiet market, showing best available.</div>', unsafe_allow_html=True)
            why = why_map(top, data, "intraday")
            cols = st.columns(3)
            for idx, (_, r) in enumerate(top.iterrows()):
                cls = "long" if r.Side == "LONG" else "short"
                chips = "".join(f"<span>{nm} {v:.0f}/{mx}</span>" for nm, v, mx in
                                [("Move", r.Move, 25), ("Volume", r.Volume, 25), ("Breakout", r.Breakout, 30),
                                 ("VWAP", r.VWAP, 10), ("Candle", r.Candle, 10)])
                brk = f"Breakout at {r['Break time']} ({r['Break level']})" if r["Break time"] != "-" else "No fresh breakout yet"
                html = f"""<div class="pick {cls}"><h3>#{idx + 1} {r.Symbol}<span class="pill {cls}">{r.Side}</span><span class="pill score">{r.Score:.0f}/100</span></h3>
                <div class="bar"><i style="width:{min(r.Score, 100):.0f}%"></i></div>
                <div class="sub"><span class="pill label" style="margin-left:0">{r.Label}</span> {brk}</div>
                <div class="grid"><div>Price<b>{r.LTP:.2f}</b></div><div>Change<b>{r["Chg %"]:+.2f}%</b></div><div>Volume<b>{r.VolX:.1f}x</b></div>
                <div>Entry<b>{r.Entry:.2f}</b></div><div>Stop<b>{r.Stop:.2f}</b></div><div>Target<b>{r.Target:.2f}</b></div></div>
                <div class="sub">Shares for Rs {risk_amt:,} risk: <b>{int(r.Qty)}</b> (risk Rs {r["Risk/sh"]:.2f} per share, reward 2x)</div>
                <div class="sub">Prev close: {r.PrevClose:.2f} ({r.PrevDate})</div>
                <div class="chips">{chips}</div>{why.get(r.Symbol, "")}</div>"""
                with cols[idx % 3]:
                    st.markdown(html, unsafe_allow_html=True)
                    if st.button("Paper trade this", key=f"pt_{r.Symbol}_{idx}"):
                        j = st.session_state.journal
                        if len(j[(j.symbol == r.Symbol) & (j.status == "OPEN")]):
                            st.warning("Already open.")
                        elif int(r.Qty) < 1:
                            st.warning("Quantity is 0 with your risk and capital settings.")
                        else:
                            add_trade(r.to_dict(), r.Label, "")
                            st.success("Saved. See the Paper trades tab.")
            st.caption("Score is for ranking only. It is not a chance of winning. Where the price has already moved past the level, entry is the current price.")
            why_notes()

    # -------------------------------------------------------- all scores
    with tabs[1]:
        if len(df):
            show = ["Symbol", "Side", "Score", "Label", "LTP", "Chg %", "VolX", "Break time", "Break level",
                    "Move", "Volume", "Breakout", "VWAP", "Candle"]
            st.dataframe(df[show], hide_index=True, width="stretch")
        if skipped:
            with st.expander(f"{len(skipped)} stock(s) skipped (filter or missing Yahoo data)"):
                st.write(", ".join(skipped))

    # -------------------------------------------------------- chart
    with tabs[2]:
        names = list(df.Symbol) if len(df) else []
        if not names:
            st.info("No data yet.")
        else:
            sym = st.selectbox("Stock", names)
            d = data[sym].copy()
            d["date"] = d.index.date
            days = sorted(set(d["date"]))[-2:]
            d = d[d["date"].isin(days)]
            t = d[d["date"] == days[-1]]
            typ = (d.High + d.Low + d.Close) / 3
            d["VWAP"] = (typ * d.Volume).groupby(d["date"]).cumsum() / d.Volume.groupby(d["date"]).cumsum().replace(0, np.nan)
            fig = go.Figure()
            fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price"))
            fig.add_trace(go.Scatter(x=d.index, y=d.VWAP, name="VWAP", line=dict(color="#f08c00", width=2)))
            row = df[df.Symbol == sym].iloc[0]
            for nm, col_ in (("Entry", "#1c7ed6"), ("Stop", "#e03131"), ("Target", "#14a44d")):
                fig.add_hline(y=float(row[nm]), line_dash="dash", line_color=col_, annotation_text=nm)
            fig.update_layout(height=580, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10),
                              xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")]))
            st.plotly_chart(fig, width="stretch")

    # -------------------------------------------------------- paper trades and journal
    with tabs[3]:
        j = st.session_state.journal
        if st.button("Check open trades (stop / target)", type="primary"):
            n_ = check_open(data, cfg)
            if n_:
                st.success(f"{n_} trade(s) closed.")
            else:
                st.info("No open trade hit its stop or target yet.")
            j = st.session_state.journal
        op = j[j.status == "OPEN"]
        st.markdown(f"##### Open trades ({len(op)})")
        if len(op):
            ltp = {s: float(d.Close.iloc[-1]) for s, d in data.items()}
            o = op[["id", "date", "time", "symbol", "side", "entry", "stop", "target", "qty", "rank", "setup"]].copy()
            o["LTP"] = o.symbol.map(ltp)
            o["Open P&L"] = ((o.LTP - o.entry) * o.qty * o.side.map({"LONG": 1, "SHORT": -1})).round(0)
            st.dataframe(o.rename(columns={"rank": "score"}), hide_index=True, width="stretch")
            a, b, c_ = st.columns(3)
            cid = a.selectbox("Close trade #", list(op.id.astype(int)))
            px = b.number_input("Exit price", 0.0, 1000000.0, float(ltp.get(op[op.id == cid].symbol.iloc[0], 0.0)), 0.05)
            if c_.button("Close it now"):
                close_trade(j.index[j.id == cid][0], px, "MANUAL", now_ist().strftime("%H:%M"), cfg)
                st.rerun()
        else:
            st.caption("No open trades.")
        cl = j[j.status != "OPEN"].copy()
        st.markdown(f"##### Closed trades ({len(cl)})")
        if len(cl):
            for c_ in ("net", "gross", "costs", "r", "relvol", "rank"):
                cl[c_] = pd.to_numeric(cl[c_], errors="coerce")
            m = st.columns(6)
            m[0].metric("Trades", len(cl))
            m[1].metric("Wins", int((cl.net > 0).sum()))
            m[2].metric("Losses", int((cl.net <= 0).sum()))
            m[3].metric("Win rate", f"{(cl.net > 0).mean() * 100:.0f}%")
            m[4].metric("Net P&L (Rs)", f"{cl.net.sum():,.0f}")
            m[5].metric("Average R", f"{cl.r.mean():.2f}")
            st.line_chart(cl.sort_values(["date", "time"]).net.cumsum().reset_index(drop=True), height=200)
            # Which setup worked best (Fresh breakout, Fast mover, ...)
            cl["setup"] = cl["setup"].replace("", "Other")
            g = cl.groupby("setup").agg(Trades=("net", "size"), Wins=("net", lambda x: int((x > 0).sum())),
                                        Net_PnL=("net", "sum"), Avg_R=("r", "mean")).reset_index()
            g["Win rate %"] = (g.Wins / g.Trades * 100).round(0)
            g = g.sort_values("Net_PnL", ascending=False)
            st.markdown("##### Which setup worked best")
            st.dataframe(g.rename(columns={"setup": "Setup", "Net_PnL": "Net P&L (Rs)", "Avg_R": "Avg R"}).round(2),
                         hide_index=True, width="stretch")
            if len(g):
                st.success(f"Best so far: {g.iloc[0]['setup']} (net Rs {g.iloc[0]['Net_PnL']:,.0f} over {int(g.iloc[0]['Trades'])} trade(s)).")
            edited = st.data_editor(cl.sort_values("id", ascending=False), hide_index=True, width="stretch",
                                    disabled=[c_ for c_ in COLS if c_ not in ("setup", "note")], key="ed")
            if st.button("Save my setup / note edits"):
                jj = st.session_state.journal
                for _, r in edited.iterrows():
                    kx = jj.index[jj.id == r["id"]]
                    jj.loc[kx, "setup"], jj.loc[kx, "note"] = r["setup"], r["note"]
                st.session_state.journal = jj
                save_journal()
                st.success("Saved.")
        st.markdown("##### Keep your journal safe")
        d1, d2 = st.columns(2)
        d1.download_button("Download journal (CSV)", st.session_state.journal.to_csv(index=False), "journal.csv", "text/csv")
        up = d2.file_uploader("Restore journal (CSV)", type="csv")
        if up is not None and st.button("Load this file"):
            st.session_state.journal = norm(pd.read_csv(up))
            save_journal()
            st.rerun()
        st.caption("Streamlit Cloud can reset saved files when the app restarts. Download your journal every evening.")


# ============================================================ BTST SCANNER (Buy Today, Sell Tomorrow)
# Uses DAILY candles. Best used between 2:30 PM and 3:25 PM IST, when today's candle is almost complete.
BTST_UNIVERSE = """RELIANCE TCS HDFCBANK ICICIBANK INFY BHARTIARTL ITC SBIN LT KOTAKBANK HINDUNILVR AXISBANK BAJFINANCE
ASIANPAINT MARUTI SUNPHARMA TITAN ULTRACEMCO NTPC ONGC POWERGRID TATASTEEL JSWSTEEL HCLTECH WIPRO TECHM ADANIPORTS
COALINDIA BAJAJFINSV NESTLEIND GRASIM HINDALCO CIPLA DRREDDY EICHERMOT BPCL HEROMOTOCO INDUSINDBK TATACONSUM APOLLOHOSP
SBILIFE HDFCLIFE BRITANNIA DIVISLAB SHRIRAMFIN TRENT BEL PNB BANKBARODA CANBK IOC GAIL VEDL DLF HAL RECLTD PFC
M&M BAJAJ-AUTO TATAMOTORS ADANIENT ADANIPOWER ADANIGREEN AMBUJACEM DABUR GODREJCP MARICO PIDILITIND HAVELLS SIEMENS ABB
CGPOWER POLYCAB BHARATFORG MOTHERSON BOSCHLTD ASHOKLEY TVSMOTOR JINDALSTEL JSWENERGY TATAPOWER NHPC LUPIN AUROPHARMA
ZYDUSLIFE TORNTPHARM MAXHEALTH PERSISTENT COFORGE MPHASIS LTIM FEDERALBNK AUBANK IDFCFIRSTB CHOLAFIN MUTHOOTFIN
HDFCAMC ICICIGI ICICIPRULI LICI JIOFIN SBICARD ZOMATO ETERNAL DMART VBL UNITDSPR INDIGO IRCTC IRFC LODHA GODREJPROP
OBEROIRLTY UPL SRF PIIND NAUKRI MAZDOCK COCHINSHIP BDL BHEL CUMMINS VOLTAS DIXON UNIONBANK INDIANB""".split()
BTST_COLS = ["id", "date", "symbol", "buy", "stop", "target", "qty", "score", "status", "exit", "exit_date", "gross",
             "costs", "net", "r", "label", "note"]


def _clean_daily(raw, t, many):
    """Same cleaning as the intraday data, but daily candles keep plain dates."""
    d = clean(raw, t, many)
    return d


@st.cache_data(ttl=300, show_spinner=False)
def fetch_daily(symbols):
    """About 6 months of daily candles (enough for the 50-day average). Bad batches or symbols are skipped."""
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tick = [s + ".NS" for s in part]
        try:
            raw = yf.download(tick, period="6mo", interval="1d", group_by="ticker",
                              auto_adjust=False, progress=False, threads=True)
        except Exception:
            continue
        for s, t in zip(part, tick):
            d = clean(raw, t, len(tick) > 1)
            if d is not None:
                d = d.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                d["Volume"] = d["Volume"].fillna(0)
            if d is not None and len(d) > 55:
                out[s] = d
    return out


@st.cache_data(ttl=300, show_spinner=False)
def fetch_nifty():
    """Nifty 50 daily candles for the market mood score. Returns None if Yahoo fails."""
    try:
        raw = yf.download("^NSEI", period="6mo", interval="1d", auto_adjust=False, progress=False)
        return clean(raw, "^NSEI", False)
    except Exception:
        return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def result_due(sym, today_str):
    """True if Yahoo shows results (earnings) today or on the next trading day. If the data is not available
    (common for Indian stocks) we return False, which means 'ignore this rule'."""
    try:
        cal = yf.Ticker(sym + ".NS").calendar
        dates = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
        today = pd.Timestamp(today_str).date()
        nxt = (pd.Timestamp(today) + pd.offsets.BDay(1)).date()
        return any(pd.Timestamp(x).date() in (today, nxt) for x in dates)
    except Exception:
        return False


def late_day(d5, chg):
    """Late-day strength penalties from today's 5-minute candles. Returns None when 5-minute data is not usable."""
    try:
        if d5 is None or len(d5) < 25:
            return None
        day = d5.index[-1].date()
        t = d5[[i.date() == day for i in d5.index]]
        if len(t) < 13:
            return None
        c = t.Close.to_numpy(float)
        h = t.High.to_numpy(float)
        o = t.Open.to_numpy(float)
        last = float(c[-1])
        pen, notes = 0, []
        vol = t.Volume.to_numpy(float)
        typ = (t.High.to_numpy(float) + t.Low.to_numpy(float) + c) / 3
        vwap = float((typ * vol).sum() / vol.sum()) if vol.sum() > 0 else float(typ.mean())
        if last < vwap:
            pen += 15
            notes.append("below VWAP -15")
        ma20 = float(d5.Close.to_numpy(float)[-20:].mean())
        if last < ma20:
            pen += 10
            notes.append("below 5-min 20 MA -10")
        h12 = h[-12:]
        lower_highs = h12[:4].max() > h12[4:8].max() > h12[8:].max()
        hour_down = c[-1] < o[-12]
        if lower_highs or hour_down:
            pen += 10
            notes.append("last hour weak -10")
        day_high = float(h.max())
        off = (day_high - last) / day_high * 100 if day_high > 0 else 0.0
        if off > 3:
            pen += 20
            notes.append(f"{off:.1f}% below day high -20")
        elif off > 1.5:
            pen += 10
            notes.append(f"{off:.1f}% below day high -10")
        ext = chg > 6
        if ext:
            pen += 5
            notes.append("extended move -5")
        core = pen - (5 if ext else 0)
        tag = "Closing strong" if core == 0 else ("Fading" if core <= 20 else "Weak close")
        return {"pen": pen, "tag": tag, "ext": ext, "notes": ", ".join(notes)}
    except Exception:
        return None


def btst_score(sym, d, P, mood_pts):
    """Score one stock 0-100 on its daily candles. Returns None if it fails the light filter."""
    d = d.copy()
    if len(d) < 52:
        return None
    c, h, l, v = (d[x].to_numpy(float) for x in ("Close", "High", "Low", "Volume"))
    close, hi, lo = c[-1], h[-1], l[-1]
    avg_vol = float(np.mean(v[-21:-1]))
    # Step 1: liquid and above Rs 100 only
    if close < P["bmin_price"] or (P.get("bmax_price") is not None and close > P["bmax_price"]) or avg_vol < P["bmin_vol"] or close <= 0:
        return None
    chg = (close / c[-2] - 1) * 100

    # Strong close (25): top 20% of the day's range or better. Closer to the high = more points.
    rng = hi - lo
    pos = (close - lo) / rng if rng > 0 else 0.0
    p_close = ramp(pos, [0.6, 0.8, 1.0], [0, 15, 25])

    # Volume expansion (25): today's volume vs the 20-day average (before today)
    vx = float(v[-1] / avg_vol) if avg_vol > 0 else 0.0
    p_vol = ramp(vx, [0, 1, 1.5, 2, 3], [0, 0, 8, 17, 25])

    # Breakout (25): at or above the 20-day high = fresh today. Yesterday's breakout = a bit less, older = less.
    # Broke above the highest high of the last 5 sessions today = smaller 'recent resistance' breakout.
    h20 = h[-21:-1].max()
    p_brk, brk_txt = 0.0, "no breakout"
    if close >= h20:
        p_brk, brk_txt = 25.0, f"at 20-day high {h20:.2f} (today)"
    else:
        h20_y = h[-22:-2].max()
        if c[-2] >= h20_y and close >= h20_y:
            p_brk, brk_txt = 20.0, f"broke 20-day high {h20_y:.2f} yesterday"
        else:
            for back in range(3, 7):  # 3 to 6 sessions ago = older breakout, only if still holding above it
                lvl = h[-21 - back + 1:-1 - back + 1].max()
                if c[-back] >= lvl and close >= lvl:
                    p_brk, brk_txt = 10.0, f"20-day high {lvl:.2f} broken {back - 1} days ago"
                    break
    if p_brk < 12 and close > h[-6:-1].max():
        p_brk, brk_txt = max(p_brk, 12.0), f"above 5-day resistance {h[-6:-1].max():.2f} today"

    # Trend support (15): above the 20-day and 50-day averages
    sma20, sma50 = c[-20:].mean(), c[-50:].mean()
    p_trend = (7.5 if close > sma20 else 0.0) + (7.5 if close > sma50 else 0.0)

    total = p_close + p_vol + p_brk + p_trend + mood_pts

    if p_brk >= 20 and p_vol >= 17:
        label = "Breakout + volume"
    elif p_brk >= 20:
        label = "Fresh breakout"
    elif p_close >= 15 and p_vol >= 17:
        label = "Strong close + volume"
    elif p_close >= 15:
        label = "Strong close"
    else:
        label = "Weak setup"

    # Trade plan: stop = below today's low or 2% below buy, whichever is closer to the buy price
    buy = close
    stop = max(lo, buy * 0.98)
    if stop >= buy:
        stop = buy * 0.98
    risk = buy - stop
    target = buy + 2 * risk
    qty = int(max(0, min(P["brisk"] // risk, P["capital"] * P["lev"] // buy))) if risk > 0 else 0
    return {"Symbol": sym, "PrevClose": round(float(c[-2]), 2), "PrevDate": d.index[-2].strftime("%a %d %b"),
            "Close": round(float(close), 2), "Chg %": round(float(chg), 2), "VolX": round(vx, 2),
            "Range %": round(float(pos * 100), 0), "Score": round(float(total), 1), "Label": label, "Breakout": brk_txt,
            "Close pts": round(p_close, 1), "Volume pts": round(p_vol, 1), "Break pts": round(p_brk, 1),
            "Trend pts": round(p_trend, 1), "Mood pts": mood_pts,
            "Buy": round(float(buy), 2), "Stop": round(float(stop), 2), "Target": round(float(target), 2),
            "Qty": qty, "Risk/sh": round(float(risk), 2), "_date": d.index[-1].strftime("%Y-%m-%d")}


# ============================================================ "WHY IS IT MOVING?" (market vs stock check + news)
# Part 1 compares the stock with the Nifty and with its sector peers. Part 2 reads free public headlines.
# Everything here is wrapped so a failure only hides the section; the card itself always loads.
import html as _html
import re
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from datetime import timezone

NSE_ANN = "https://www.nseindia.com/companies-listing/corporate-filings-announcements"

# Peer groups (used for the sector check). A stock not listed here simply skips the sector part.
SECTORS = {
    "Bank": "HDFCBANK ICICIBANK SBIN KOTAKBANK AXISBANK INDUSINDBK PNB BANKBARODA CANBK FEDERALBNK AUBANK IDFCFIRSTB BANDHANBNK UNIONBANK INDIANB RBLBANK YESBANK",
    "IT": "TCS INFY HCLTECH WIPRO TECHM LTIM PERSISTENT COFORGE MPHASIS OFSS KPITTECH TATAELXSI LTTS",
    "FMCG": "HINDUNILVR ITC NESTLEIND BRITANNIA DABUR GODREJCP MARICO COLPAL TATACONSUM VBL UBL PGHH PATANJALI",
    "Auto": "MARUTI M&M BAJAJ-AUTO EICHERMOT HEROMOTOCO TVSMOTOR ASHOKLEY TATAMOTORS BALKRISIND MRF BOSCHLTD MOTHERSON",
    "Pharma": "SUNPHARMA CIPLA DRREDDY LUPIN AUROPHARMA ZYDUSLIFE TORNTPHARM DIVISLAB ALKEM MANKIND BIOCON GLENMARK LAURUSLABS",
    "Metal": "TATASTEEL JSWSTEEL HINDALCO VEDL JINDALSTEL SAIL NMDC NATIONALUM HINDZINC APLAPOLLO JSL",
    "Energy": "RELIANCE ONGC BPCL IOC GAIL COALINDIA NTPC POWERGRID TATAPOWER ADANIPOWER ADANIGREEN NHPC JSWENERGY OIL HINDPETRO PETRONET",
    "Finance": "BAJFINANCE BAJAJFINSV SHRIRAMFIN CHOLAFIN MUTHOOTFIN RECLTD PFC SBILIFE HDFCLIFE ICICIGI ICICIPRULI HDFCAMC SBICARD LICI JIOFIN",
    "Realty": "DLF LODHA GODREJPROP OBEROIRLTY PRESTIGE PHOENIXLTD BRIGADE",
    "Capital goods": "LT SIEMENS ABB CGPOWER POLYCAB HAVELLS BHEL CUMMINS BEL HAL BDL MAZDOCK COCHINSHIP VOLTAS DIXON",
}
SECTOR_OF = {s: sec for sec, names in SECTORS.items() for s in names.split()}

NAMES = {
    "RELIANCE": "Reliance Industries", "TCS": "TCS Tata Consultancy", "HDFCBANK": "HDFC Bank", "ICICIBANK": "ICICI Bank",
    "INFY": "Infosys", "BHARTIARTL": "Bharti Airtel", "ITC": "ITC Ltd", "SBIN": "State Bank of India", "LT": "Larsen & Toubro",
    "KOTAKBANK": "Kotak Mahindra Bank", "HINDUNILVR": "Hindustan Unilever", "AXISBANK": "Axis Bank", "BAJFINANCE": "Bajaj Finance",
    "ASIANPAINT": "Asian Paints", "MARUTI": "Maruti Suzuki", "SUNPHARMA": "Sun Pharma", "TITAN": "Titan Company",
    "ULTRACEMCO": "UltraTech Cement", "NTPC": "NTPC", "ONGC": "ONGC", "POWERGRID": "Power Grid", "TATASTEEL": "Tata Steel",
    "JSWSTEEL": "JSW Steel", "HCLTECH": "HCL Technologies", "WIPRO": "Wipro", "TECHM": "Tech Mahindra", "ADANIPORTS": "Adani Ports",
    "COALINDIA": "Coal India", "BAJAJFINSV": "Bajaj Finserv", "NESTLEIND": "Nestle India", "GRASIM": "Grasim", "HINDALCO": "Hindalco",
    "CIPLA": "Cipla", "DRREDDY": "Dr Reddys", "EICHERMOT": "Eicher Motors", "BPCL": "BPCL", "HEROMOTOCO": "Hero MotoCorp",
    "INDUSINDBK": "IndusInd Bank", "TATACONSUM": "Tata Consumer", "APOLLOHOSP": "Apollo Hospitals", "SBILIFE": "SBI Life",
    "HDFCLIFE": "HDFC Life", "BRITANNIA": "Britannia", "DIVISLAB": "Divis Laboratories", "SHRIRAMFIN": "Shriram Finance",
    "TRENT": "Trent", "BEL": "Bharat Electronics", "PNB": "Punjab National Bank", "BANKBARODA": "Bank of Baroda", "CANBK": "Canara Bank",
    "IOC": "Indian Oil", "GAIL": "GAIL India", "VEDL": "Vedanta", "DLF": "DLF", "HAL": "Hindustan Aeronautics", "RECLTD": "REC Ltd",
    "PFC": "Power Finance Corporation", "SAIL": "SAIL Steel Authority", "NMDC": "NMDC", "IDFCFIRSTB": "IDFC First Bank",
    "M&M": "Mahindra & Mahindra", "BAJAJ-AUTO": "Bajaj Auto", "TATAMOTORS": "Tata Motors", "ADANIENT": "Adani Enterprises",
    "ADANIPOWER": "Adani Power", "ADANIGREEN": "Adani Green", "AMBUJACEM": "Ambuja Cements", "DABUR": "Dabur", "GODREJCP": "Godrej Consumer",
    "MARICO": "Marico", "PIDILITIND": "Pidilite", "HAVELLS": "Havells", "SIEMENS": "Siemens India", "ABB": "ABB India",
    "CGPOWER": "CG Power", "POLYCAB": "Polycab", "BHARATFORG": "Bharat Forge", "MOTHERSON": "Samvardhana Motherson",
    "BOSCHLTD": "Bosch Ltd", "ASHOKLEY": "Ashok Leyland", "TVSMOTOR": "TVS Motor", "JINDALSTEL": "Jindal Steel", "JSWENERGY": "JSW Energy",
    "TATAPOWER": "Tata Power", "NHPC": "NHPC", "LUPIN": "Lupin", "AUROPHARMA": "Aurobindo Pharma", "ZYDUSLIFE": "Zydus Lifesciences",
    "TORNTPHARM": "Torrent Pharma", "MAXHEALTH": "Max Healthcare", "PERSISTENT": "Persistent Systems", "COFORGE": "Coforge",
    "MPHASIS": "Mphasis", "LTIM": "LTIMindtree", "FEDERALBNK": "Federal Bank", "AUBANK": "AU Small Finance Bank", "CHOLAFIN": "Chola Finance",
    "MUTHOOTFIN": "Muthoot Finance", "HDFCAMC": "HDFC AMC", "ICICIGI": "ICICI Lombard", "ICICIPRULI": "ICICI Prudential Life",
    "LICI": "LIC India", "JIOFIN": "Jio Financial", "SBICARD": "SBI Cards", "ZOMATO": "Zomato", "ETERNAL": "Eternal Zomato", "DMART": "DMart Avenue Supermarts",
    "VBL": "Varun Beverages", "UNITDSPR": "United Spirits", "INDIGO": "InterGlobe IndiGo", "IRCTC": "IRCTC", "IRFC": "IRFC",
    "LODHA": "Lodha Macrotech", "GODREJPROP": "Godrej Properties", "OBEROIRLTY": "Oberoi Realty", "UPL": "UPL", "SRF": "SRF",
    "PIIND": "PI Industries", "NAUKRI": "Info Edge Naukri", "MAZDOCK": "Mazagon Dock", "COCHINSHIP": "Cochin Shipyard", "BDL": "Bharat Dynamics",
    "BHEL": "BHEL", "CUMMINS": "Cummins India", "VOLTAS": "Voltas", "DIXON": "Dixon Technologies", "UNIONBANK": "Union Bank of India",
    "INDIANB": "Indian Bank", "JUBLFOOD": "Jubilant FoodWorks", "KALYANKJIL": "Kalyan Jewellers", "PAYTM": "Paytm One97", "NYKAA": "Nykaa FSN",
    "TATAELXSI": "Tata Elxsi", "OFSS": "Oracle Financial Services", "ABCAPITAL": "Aditya Birla Capital", "YESBANK": "Yes Bank",
    "RBLBANK": "RBL Bank", "BANDHANBNK": "Bandhan Bank", "IDEA": "Vodafone Idea", "TATACOMM": "Tata Communications", "PATANJALI": "Patanjali Foods",
}

# keyword -> label (simple matching, first match wins). A pattern can also be a function(title_lower) -> bool.
_RES_WORD = r"\b(results?|earnings|quarterly (net )?(profit|loss)|net (profit|loss)|profit after tax|q[1-4]( ?fy ?\d{2,4})?( (numbers|profit|loss|net|revenue|earnings|results?))?)\b"
_RES_DONE = r"\b(announce[sd]?|report(s|ed)?|post(s|ed)?|declare[sd]?|clock(s|ed)?|logs?|logged|record(s|ed)?|beats?|misses?|swings? to|turns? to|rises?|rose|jumps?|jumped|falls?|fell|dips?|dipped|slumps?|slumped|surges?|surged|declines?|declined|grows?|grew|soars?|drops?|dropped)\b"
_RES_FUTURE = r"\b(to|will|may|set to|likely to|scheduled to|expected to|ahead of|date|preview|what to expect|board meeting|technical|trader|analysis|readings?)\b"


def _is_results(t):
    if not (re.search(_RES_WORD, t) and re.search(_RES_DONE, t)):
        return False
    if re.search(r"\b(to|will|may|set to|likely to|scheduled to|expected to)\s+(announce|report|post|declare)", t):
        return False
    if re.search(r"ahead of|preview|what to expect|results? date|board meeting|technical|trader|readings?", t):
        return False
    return True


def _is_regulatory(t):
    if re.search(r"\bncds?\b|non-?convertible|debentures?|\bbonds?\b|allot|trading window", t):
        return False
    if re.search(r"show[- ]cause|\bfraud|\braid(s|ed)?\b|\bprobe[sd]?\b|\bpenalt(y|ies)\b|\bfined?\b|investigation|\bcbi\b|enforcement directorate|\bed (raid|probe|summons)", t):
        return True
    if re.search(r"\bsebi\b.{0,50}\b(notice|order|probe|penalty|fine[sd]?|action|bars?|barred|ban(s|ned)?|investigat\w*|summons)\b", t):
        return True
    if re.search(r"\b(notice|order|probe|penalty|fine[sd]?|action)\b.{0,30}\bsebi\b", t):
        return True
    return False


def _is_downgrade(t):
    if re.search(r"crisil|icra|care ratings|india ratings|moody|fitch|s&p|credit rating|rating agency", t):
        return False
    return bool(re.search(
        r"\bdowngrade[sd]?\b|\b(cuts?|lowers?|slash(es|ed)?|trims?|reduces?)\b.{0,20}\b(target|price target|tp|rating)\b"
        r"|\btarget( price)?\b.{0,15}\b(cut|slashed|lowered|reduced)\b|\b(sell|reduce|underperform|underweight) (rating|call)\b"
        r"|\bto (sell|reduce|underperform|underweight)\b", t))


TAGS = [
    ("Results/Earnings", _is_results),
    ("Order win/Contract", r"order|contract|bags|wins|secures|awarded|deal worth"),
    ("Upgrade/Target price", r"upgrade|target price|raises target|buy rating|initiates coverage|outperform|overweight"),
    ("Downgrade", _is_downgrade),
    ("Block/Bulk deal", r"block deal|bulk deal|stake sale|offloads|picks up stake"),
    ("Dividend/Bonus/Split", r"dividend|bonus|stock split|record date|buyback"),
    ("Acquisition/Merger", r"acqui|merger|takeover|buys stake|demerger"),
    ("Regulatory/Fraud/Probe", _is_regulatory),
    ("Management change", r"resign|appoints|appointed|steps down|new ceo|new md|cfo|chairman"),
]

_NEWS_CACHE = {}
_NEWS_LOCK = threading.Lock()
NEWS_TTL = 600  # cache news for 10 minutes


def tag_headline(title):
    t = title.lower()
    for label, pat in TAGS:
        if (pat(t) if callable(pat) else re.search(pat, t)):
            return label
    return ""


def _http_get(url, timeout=5):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; IntradayHunter/3)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _relevant(title, sym, name):
    t = title.lower()
    first = name.split()[0].lower() if name else ""
    return (len(first) >= 3 and first in t) or sym.lower() in t


def _google_news(sym, name):
    q = f'"{name}" (NSE OR share OR stock) when:2d'
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
    root = ET.fromstring(_http_get(url))
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        src = (it.findtext("source") or "").strip()
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3]
        pub = it.findtext("pubDate")
        when = parsedate_to_datetime(pub).astimezone(timezone.utc) if pub else None
        if title and when is not None and _relevant(title, sym, name):
            out.append({"title": title, "link": it.findtext("link") or "", "source": src or "Google News", "when": when})
    return out


def _yahoo_news(sym, name):
    items = yf.Ticker(sym + ".NS").news or []
    out = []
    for it in items:
        c = it.get("content") or it
        title = (c.get("title") or "").strip()
        link = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or c.get("link") or "")
        src = (c.get("provider") or {}).get("displayName") or c.get("publisher") or "Yahoo Finance"
        pub = c.get("pubDate") or c.get("displayTime")
        if pub:
            when = pd.Timestamp(pub).tz_convert("UTC") if pd.Timestamp(pub).tzinfo else pd.Timestamp(pub, tz="UTC")
        elif c.get("providerPublishTime"):
            when = pd.Timestamp(int(c["providerPublishTime"]), unit="s", tz="UTC")
        else:
            continue
        if title:
            out.append({"title": title, "link": link, "source": src, "when": when.to_pydatetime()})
    return out


def get_news(sym):
    """Top 3 headlines from the last 48 hours. Google News first, then Yahoo. Any failure is skipped silently.
    Results are cached for 10 minutes. Runs in worker threads, so it does not use st.* calls."""
    now = _time.time()
    with _NEWS_LOCK:
        hit = _NEWS_CACHE.get(sym)
        if hit and now - hit[0] < NEWS_TTL:
            return hit[1]
    name = NAMES.get(sym, sym)
    items = []
    for fn in (_google_news, _yahoo_news):
        try:
            items = fn(sym, name)
        except Exception:
            items = []
        cutoff = datetime.now(timezone.utc).timestamp() - 48 * 3600
        items = [i for i in items if i["when"].timestamp() >= cutoff]
        if items:
            break
    items.sort(key=lambda i: i["when"], reverse=True)
    seen, res = set(), []
    for i in items:
        key = i["title"].lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        age_h = (datetime.now(timezone.utc).timestamp() - i["when"].timestamp()) / 3600
        res.append({"title": i["title"], "link": i["link"], "source": i["source"], "age_h": max(age_h, 0),
                    "tag": tag_headline(i["title"])})
        if len(res) == 3:
            break
    with _NEWS_LOCK:
        _NEWS_CACHE[sym] = (now, res)
    return res


def ago(h):
    if h < 1:
        return f"{max(int(h * 60), 1)}m ago"
    if h < 48:
        return f"{int(h)}h ago"
    return f"{int(h // 24)}d ago"


def pct_change_map(data, kind):
    """Today's % change for every loaded stock (used for the sector peer check)."""
    out = {}
    for sym, d in data.items():
        try:
            if kind == "daily":
                c = d.Close.to_numpy(float)
                out[sym] = (c[-1] / c[-2] - 1) * 100
            else:
                days = d.index.date
                prev = d.Close[days != days[-1]]
                out[sym] = (float(d.Close.iloc[-1]) / float(prev.iloc[-1]) - 1) * 100
        except Exception:
            continue
    return out


def shared_sector_pcts(extra_syms=()):
    """ONE source for the sector peer check on every tab: daily candles, the full peer list in SECTORS,
    today's close vs the previous close. Returns {symbol: % change}."""
    base = tuple(sorted(set(SECTOR_OF) | set(BTST_UNIVERSE)))
    try:
        dd = dict(fetch_daily(base))
    except Exception:
        dd = {}
    miss = tuple(sorted(set(extra_syms) - set(dd)))
    if miss:
        try:
            dd.update(fetch_daily(miss))
        except Exception:
            pass
    return pct_change_map(dd, "daily")


def nifty_pct():
    try:
        n = fetch_nifty()
        c = n.Close.to_numpy(float)
        return float((c[-1] / c[-2] - 1) * 100)
    except Exception:
        return None


def sector_pct(sym, pmap):
    """Median % change of the other stocks in the same sector (needs at least 2 peers)."""
    sec = SECTOR_OF.get(sym)
    if not sec:
        return None, None
    peers = [pmap[p] for p in SECTORS[sec].split() if p != sym and p in pmap]
    if len(peers) < 2:
        return None, None
    return float(np.median(peers)), sec


_RALLY = re.compile(r"(sector|sectoral|industry|index)\W.{0,60}(rally|rallies|rallied|surge|surges|surged|jump|jumps|jumped|gain|gains)"
                    r"|(rally|rallies|rallied|surge|surges|surged)\W.{0,60}(sector|sectoral|industry)", re.I)


def sector_rally_news(news, sec):
    """True when a fetched headline talks about a sector-wide rally."""
    for x in news or []:
        t = x.get("title", "")
        if _RALLY.search(t):
            return True
        if sec and re.search(re.escape(sec.split()[0]) + r".{0,25}(stocks|shares|index).{0,40}(rally|rallies|rallied|surge|surges|surged)", t, re.I):
            return True
    return False


_MKT_NEWS = re.compile(r"(nifty|sensex|market|markets|dalal street|equities|indices)\W.{0,60}(rally|rallies|rallied|surge|surges|surged|jump|jumps|jumped|gain|gains|soar|soars|soared|climb|climbs|tumble|tumbles|crash|fall|falls|slump|slumps|sink|sinks|drop|drops)", re.I)


def sector_market_headline(news, sec, label):
    """A fetched headline about the sector (Sector-driven) or the market (Market-driven), or None."""
    for x in news or []:
        t = x.get("title", "")
        if label == "Sector-driven":
            if _RALLY.search(t) or (sec and re.search(re.escape(sec.split()[0]) + r".{0,25}(stocks|shares|index|sector).{0,40}(rally|rallies|rallied|surge|surges|surged|soar|soars|soared|jump|jumps|jumped|gain|gains)", t, re.I)):
                return x
        elif _MKT_NEWS.search(t):
            return x
    return None


def classify(c, n, s, news=None, sec=None):
    """Market-driven / Sector-driven / Stock-specific. d = +1 for an up move, -1 for a down move."""
    if n is None:
        return "Mixed signals"
    d = 1 if c >= 0 else -1
    if abs(c - n) <= 1.0:
        return "Market-driven"
    if s is not None and d * (s - n) >= 2.0 and abs(c - s) <= 2.0:
        return "Sector-driven"
    if d == 1 and sector_rally_news(news, sec):
        return "Sector-driven"
    if s is not None and d * (c - n) >= 3.0 and d * (c - s) >= 2.0:
        return "Stock-specific"
    return "Mixed signals"


_WEAK_NEWS = re.compile(r"open interest|\bOI\b|volume|technical|trader analysis|\bcharts?\b|support and resistance|RSI|moving average", re.I)


def _is_weak_news(t):
    """True for headlines about open interest, volume or technical analysis (not a company event)."""
    return bool(_WEAK_NEWS.search(t or ""))


def why_html(sym, c, n, s, sec, news, show_news=True):
    label = classify(c, n, s, news, sec)
    nums = [f"Stock {c:+.1f}%"]
    if n is not None:
        nums.append(f"Nifty {n:+.1f}%")
    if s is not None:
        nums.append(f"{sec} peers {s:+.1f}%")
    extra = ""
    if label in ("Sector-driven", "Market-driven"):
        summary = "No stock-specific news found. Move follows the sector/market."
        sm = sector_market_headline(news, sec, label)
        if sm:
            extra = f'<div class="sub">Reason: {_html.escape(sm["title"][:90])} ({ago(sm["age_h"])})</div>'
    elif label == "Stock-specific" and news and all(_is_weak_news(x["title"]) for x in news):
        summary = "Unconfirmed: check NSE announcements"
    elif news:
        pool = [x for x in news if not _is_weak_news(x["title"])] if label == "Stock-specific" else news
        top = next((x for x in pool if x["tag"]), pool[0])
        reason = top["tag"] or _html.escape(top["title"][:70])
        reason = f"{reason} headline ({ago(top['age_h'])})" if top["tag"] else f"{reason} ({ago(top['age_h'])})"
        summary = f"{label} move. Possible reason: {reason}."
    elif label == "Stock-specific":
        summary = "Unconfirmed: check NSE announcements"
    else:
        summary = "No clear driver found. No fresh news found." if show_news else "No clear driver found."
    h = f'<div class="why"><b>Why is it moving?</b> <span class="pill label" style="margin-left:4px">{label}</span>'
    h += f'<div class="sub">{" | ".join(nums)}</div><div>{summary}</div>{extra}'
    if show_news:
        if news:
            for x in news:
                tag = f'<i class="tg">{x["tag"]}</i> ' if x["tag"] else ""
                url = _html.escape(x["link"], quote=True)
                h += (f'<div class="nw">{tag}<a href="{url}" target="_blank" rel="noopener noreferrer">{_html.escape(x["title"][:110])}</a>'
                      f' <span class="sub">{_html.escape(x["source"])}, {ago(x["age_h"])}</span></div>')
        elif label not in ("Stock-specific", "Sector-driven", "Market-driven"):
            h += '<div class="sub">No fresh news found. Move may be market or sector driven.</div>'
    h += f'<div class="sub"><a href="{NSE_ANN}" target="_blank" rel="noopener noreferrer">NSE corporate announcements</a></div></div>'
    return h


def why_map(top, data, kind):
    """Build the 'Why is it moving?' block for each card in `top` (a DataFrame of the cards shown).
    News is only fetched for these top stocks. Returns {} if the switch is off or anything fails."""
    if not show_why or not len(top):
        return {}
    try:
        n = nifty_pct()
        syms = list(top.Symbol)
        pmap = shared_sector_pcts(syms)
        news = {}
        try:
            with ThreadPoolExecutor(max_workers=5) as ex:
                futs = {s: ex.submit(get_news, s) for s in syms}
                for s, f in futs.items():
                    try:
                        news[s] = f.result(timeout=8)
                    except Exception:
                        news[s] = []
        except Exception:
            news = {}
        out = {}
        for _, r in top.iterrows():
            try:
                sp, sec = sector_pct(r.Symbol, pmap)
                chg = pmap.get(r.Symbol, float(r["Chg %"]))
                out[r.Symbol] = why_html(r.Symbol, chg, n, sp, sec, news.get(r.Symbol, []))
            except Exception:
                continue
        return out
    except Exception:
        return {}


def why_notes():
    """Small warning note and the 'How the move reason works' box."""
    if not show_why:
        return
    st.caption("News is fetched from free public sources and can be delayed or incomplete. Always check NSE/BSE announcements "
               "and company results dates before taking a trade.")
    with st.expander("ℹ️ How the move reason works", expanded=False):
        st.markdown("""
Each top card compares the stock's move today with the **Nifty 50** and with its **sector peers** (the middle move of other stocks in the same sector, from one shared calculation on daily prices, so both tabs show the same number):
- **Market-driven:** the stock moved within 1 point of the Nifty.
- **Sector-driven:** its sector is up strongly (2 points or more above the Nifty) and the stock is within 2 points of the sector, or a headline mentions a sector rally.
- **Stock-specific:** the stock beat the Nifty by 3 points or more AND beat its sector peers by 2 points or more. If no relevant company news is found, it shows "Unconfirmed: check NSE announcements".
- **Mixed signals:** none of the above fits.

For the top stocks only, the latest headlines from the last 48 hours are read from Google News (then Yahoo Finance). Each headline gets a simple keyword tag, like Results or Order win. The one-line summary only says a **possible reason**, never a fact. Turn this off with the sidebar switch if the app feels slow.
""")


# ---- BTST journal (separate from the intraday journal, saved in its own file)
def btst_norm(df):
    for c_ in BTST_COLS:
        if c_ not in df.columns:
            df[c_] = np.nan
    df = df[BTST_COLS].copy()
    for c_ in ("date", "symbol", "status", "exit_date", "label", "note"):
        df[c_] = df[c_].fillna("").astype(str)
    for c_ in ("id", "buy", "stop", "target", "qty", "score", "exit", "gross", "costs", "net", "r"):
        df[c_] = pd.to_numeric(df[c_], errors="coerce")
    return df


def btst_load():
    if os.path.exists(BTST_JOURNAL):
        try:
            return btst_norm(pd.read_csv(BTST_JOURNAL))
        except Exception:
            pass
    return btst_norm(pd.DataFrame(columns=BTST_COLS))


def btst_save():
    try:
        st.session_state.btst_journal.to_csv(BTST_JOURNAL, index=False)
    except Exception:
        pass


def btst_add(r):
    j = st.session_state.btst_journal
    nid = int(pd.to_numeric(j["id"], errors="coerce").max() + 1) if len(j) else 1
    new = {"id": nid, "date": r["_date"], "symbol": r["Symbol"], "buy": r["Buy"], "stop": r["Stop"], "target": r["Target"],
           "qty": r["Qty"], "score": r["Score"], "status": "OPEN", "label": r["Label"]}
    st.session_state.btst_journal = btst_norm(pd.concat([j, pd.DataFrame([new])], ignore_index=True))
    btst_save()


def btst_close(i, price, when):
    j = st.session_state.btst_journal
    r = j.loc[i]
    q = float(r.qty)
    gross = (price - r.buy) * q
    costs = 2 * cfg["flat"] + cfg["pct"] / 100 * (r.buy + price) * q
    risk = (r.buy - r.stop) * q
    j.loc[i, ["status", "exit", "exit_date"]] = ["CLOSED", round(price, 2), when]
    j.loc[i, ["gross", "costs", "net"]] = [round(gross, 2), round(costs, 2), round(gross - costs, 2)]
    j.loc[i, "r"] = round((gross - costs) / risk, 2) if risk > 0 else np.nan
    st.session_state.btst_journal = j
    btst_save()


def _btst_body():
    if "btst_journal" not in st.session_state:
        st.session_state.btst_journal = btst_load()
    st.markdown('<div class="warn"><b>BTST carries overnight risk.</b> News or global markets can make the stock open lower '
                'than your stop-loss. Use small size.</div>', unsafe_allow_html=True)
    st.markdown('<div class="note">Use <b>CNC (delivery)</b> product to buy, and sell it the next day. Check your broker\'s BTST rules '
                'and short-delivery penalty. This tool is for paper trading and learning, and is not investment advice.</div>',
                unsafe_allow_html=True)
    with st.expander("ℹ️ How the BTST score works", expanded=False):
        st.markdown("""
Best used between **2:30 PM and 3:25 PM IST**, when today's candle is almost finished. Each stock gets up to **100 points**:
- **Strong close (25):** price is in the top 20% of today's high-low range. Closer to the day high = more points.
- **Volume expansion (25):** today's volume versus the 20-day average. 1.5x = a little, 2x = medium, 3x or more = full. (Early in the day volume looks low because the day is not finished.)
- **Breakout (25):** price is at or above the 20-day high (full points), broke it yesterday (20), broke it a few days ago and holds (10), or just cleared the last 5 days' high (12).
- **Trend support (15):** price above the 20-day average (7.5) and the 50-day average (7.5).
- **Late-day penalties (from 5-minute candles, taken off the score):** price below today's VWAP -15; below the 5-minute 20 average -10; last hour makes lower highs or closes below where it opened -10; more than 1.5% below the day high -10 (more than 3% -20); up more than 6% today -5 and tagged "Extended move". Card tag: **Closing strong** (no penalty), **Fading** (some), **Weak close** (heavy). If 5-minute data is missing for a stock, no penalty is applied and the card says so.
- **Market mood (10):** the Nifty 50 is up today or above its 20-day average. If not, 0 points and a warning.

Only large liquid stocks above Rs 100 are scanned. Stocks with results due today or tomorrow are skipped when Yahoo shows that date (it often does not for Indian stocks, so check news yourself).
**Plan:** buy near the close. Stop = below today's low or 2% under the buy price, whichever is closer. Target = 2x the risk. Plan to sell in the first 30 to 60 minutes next morning, or at the stop.
""")
    top_c = st.columns([1, 3])
    if top_c[0].button("Refresh BTST data", key="bt_refresh"):
        st.cache_data.clear()
        st.rerun()

    with st.spinner("Getting daily prices..."):
        try:
            ddata = fetch_daily(tuple(BTST_UNIVERSE))
        except Exception as e:
            ddata = {}
            st.error(f"Could not get prices: {e}")
        nifty = fetch_nifty()
    if not ddata:
        st.warning("No daily data came back from Yahoo Finance. Press Refresh BTST data in a minute.")
        return

    # Market mood (10): Nifty up today OR above its 20-day average
    mood_pts, nifty_txt = 0.0, "Nifty data not available"
    if nifty is not None and len(nifty) > 21:
        nc = nifty.Close.to_numpy(float)
        up = nc[-1] > nc[-2]
        above = nc[-1] > nc[-20:].mean()
        mood_pts = 10.0 if (up or above) else 0.0
        nifty_txt = f"Nifty {nc[-1]:,.0f} ({(nc[-1] / nc[-2] - 1) * 100:+.2f}% today, {'above' if above else 'below'} its 20-day average)"
        if mood_pts == 0:
            st.markdown('<div class="warn"><b>Market is weak today, be careful with BTST.</b></div>', unsafe_allow_html=True)
    else:
        st.info("Nifty 50 data is not available right now, so market mood gets 0 points.")

    latest = max(d.index[-1] for d in ddata.values())
    try:
        d5all = fetch(tuple(BTST_UNIVERSE))
    except Exception:
        d5all = {}
    P2 = dict(bmax_price=(ps_max if ps_on else None), bmin_price=bmin_price, bmin_vol=bmin_vol, brisk=brisk_amt, capital=capital, lev=lev)
    rows, skipped = [], []
    for sym, d in ddata.items():
        try:
            if d.index[-1].date() != latest.date():  # stale or halted stock
                skipped.append(sym)
                continue
            r = btst_score(sym, d, P2, mood_pts)
            if r:
                r["Base score"] = r["Score"]
                r["Late pen"] = 0
                r["Late tag"] = "No 5-min data"
                r["Late notes"] = ""
                r["Extended"] = False
                d5 = d5all.get(sym)
                if d5 is not None and len(d5) and d5.index[-1].date() == d.index[-1].date():
                    ld = late_day(d5, r["Chg %"])
                    if ld:
                        r["Late pen"] = ld["pen"]
                        r["Late tag"] = ld["tag"]
                        r["Late notes"] = ld["notes"]
                        r["Extended"] = ld["ext"]
                        r["Score"] = round(max(0.0, r["Score"] - ld["pen"]), 1)
                rows.append(r)
            else:
                skipped.append(sym)
        except Exception:
            skipped.append(sym)
    if rows:
        df = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    else:
        df = pd.DataFrame()

    # Skip stocks with results due (only checked for the best 20, to keep it fast)
    due = []
    if len(df):
        for sym in list(df.Symbol.head(20)):
            if result_due(sym, latest.strftime("%Y-%m-%d")):
                due.append(sym)
        df = df[~df.Symbol.isin(due)].reset_index(drop=True)

    k = st.columns(4)
    for col, val, lab in zip(k, [len(ddata), len(df), int((df.Score >= btst_min).sum()) if len(df) else 0,
                                 now_ist().strftime("%H:%M:%S")],
                             ["Stocks scanned", "Passed liquidity filter", f"Score {btst_min}+", "Last updated (IST)"]):
        col.markdown(f'<div class="kpi"><b>{val}</b><span>{lab.upper()}</span></div>', unsafe_allow_html=True)
    if ps_on:
        n_rng = sum(1 for d_ in ddata.values() if len(d_) and ps_min <= float(d_["Close"].iloc[-1]) <= ps_max)
        st.markdown(f"**Price screen ON: Rs {ps_min:,.0f} to Rs {ps_max:,.0f}, {n_rng} stocks in range**")
    n_pass = len(df)
    n_good = int((df.Score >= btst_min).sum()) if n_pass else 0
    st.markdown(f"**Stocks scanned: {len(ddata)}, Passed basic filter: {n_pass}, Scored above minimum: {n_good}**")
    st.caption(f"{nifty_txt} · latest daily candle: {latest.strftime('%d %b %Y')}"
               + (f" · skipped, result due: {', '.join(due)}" if due else ""))
    n = now_ist()
    if not (n.weekday() < 5 and dtime(14, 30) <= n.time() <= dtime(15, 30)):
        st.caption("Outside the best BTST window (2:30 PM to 3:25 PM IST). Today's candle may be incomplete or from an earlier day.")

    t1, t2 = st.tabs(["🌙 Top 10 BTST", "📒 BTST paper trades"])
    with t1:
        if not len(df):
            st.info("No stocks match this price range. Try a higher maximum price or a lower minimum score." if ps_on else "No stock passed the filter. Try lowering the volume filter in the sidebar.")
        else:
            good = df[df.Score >= btst_min].head(10)
            if len(good):
                top, ref_only = good, False
            elif ps_on:
                top, ref_only = df.head(0), True
                st.info("No stocks match this price range. Try a higher maximum price or a lower minimum score.")
            else:
                top, ref_only = df.head(3), True
                st.markdown('<div class="warn">No good BTST setup today. Skipping is also a good trade.<br>'
                            'Top 3 shown for reference only.</div>', unsafe_allow_html=True)
            why = why_map(top, ddata, "daily")
            cols = st.columns(3)
            for idx, (_, r) in enumerate(top.iterrows()):
                chips = "".join(f"<span>{nm} {v:.0f}/{mx}</span>" for nm, v, mx in
                                [("Close", r["Close pts"], 25), ("Volume", r["Volume pts"], 25), ("Breakout", r["Break pts"], 25),
                                 ("Trend", r["Trend pts"], 15), ("Mood", r["Mood pts"], 10)])
                late_pills = ""
                if r["Late tag"] != "No 5-min data":
                    late_pills = f'<span class="pill label">{r["Late tag"]}</span>'
                if r["Extended"]:
                    late_pills += '<span class="pill label">Extended move</span>'
                late_line = ""
                if r["Late tag"] != "No 5-min data":
                    late_line = (f'<div class="sub">Late-day penalty: <b>{("-" + str(int(r["Late pen"]))) if r["Late pen"] else "0"}</b> (score before penalty {r["Base score"]:.0f})'
                                 + (f' · {r["Late notes"]}' if r["Late notes"] else "") + '</div>')
                html = f"""<div class="pick long"><h3>#{idx + 1} {r.Symbol}<span class="pill score">{r.Score:.0f}/100</span></h3>
                <div class="bar"><i style="width:{min(r.Score, 100):.0f}%"></i></div>
                <div class="sub"><span class="pill label" style="margin-left:0">{r.Label}</span>{late_pills} Closed at {r["Range %"]:.0f}% of day range · {r.Breakout}</div>
                <div class="grid"><div>Close<b>{r.Close:.2f}</b></div><div>Change<b>{r["Chg %"]:+.2f}%</b></div><div>Volume<b>{r.VolX:.1f}x</b></div>
                <div>Entry<b>{r.Buy:.2f}</b></div><div>Stop<b>{r.Stop:.2f}</b></div><div>Target<b>{r.Target:.2f}</b></div></div>
                <div class="sub">Shares for Rs {brisk_amt:,} risk: <b>{int(r.Qty)}</b> (risk Rs {r["Risk/sh"]:.2f} per share, reward 2x)<br>
                Sell in the first 30 to 60 minutes tomorrow, or at the stop.</div>
                <div class="sub">Prev close: {r.PrevClose:.2f} ({r.PrevDate})</div>
                {late_line}<div class="chips">{chips}</div>{why.get(r.Symbol, "")}</div>"""
                with cols[idx % 3]:
                    st.markdown(html, unsafe_allow_html=True)
                    if st.button("Paper trade this BTST", key=f"bt_{r.Symbol}_{idx}"):
                        j = st.session_state.btst_journal
                        if len(j[(j.symbol == r.Symbol) & (j.status == "OPEN")]):
                            st.warning("Already open.")
                        elif int(r.Qty) < 1:
                            st.warning("Quantity is 0 with your risk and capital settings.")
                        else:
                            btst_add(r.to_dict())
                            st.success("Saved. See the BTST paper trades tab.")
            st.caption("Score is for ranking only. It is not a chance of winning. A gap down overnight can skip right past your stop.")
            why_notes()
            with st.expander("All scores"):
                show = ["Symbol", "Score", "Base score", "Late pen", "Late tag", "Label", "Close", "Chg %", "VolX", "Range %", "Breakout",
                        "Close pts", "Volume pts", "Break pts", "Trend pts", "Mood pts"]
                st.dataframe(df[show], hide_index=True, width="stretch")
                if skipped:
                    st.write("Skipped: " + ", ".join(skipped))

    with t2:
        j = st.session_state.btst_journal
        op = j[j.status == "OPEN"]
        st.markdown(f"##### Open BTST trades ({len(op)})")
        if len(op):
            ltp = {s: float(d.Close.iloc[-1]) for s, d in ddata.items()}
            o = op[["id", "date", "symbol", "buy", "stop", "target", "qty", "score", "label"]].copy()
            o["Last price"] = o.symbol.map(ltp)
            o["Open P&L"] = ((o["Last price"] - o.buy) * o.qty).round(0)
            st.dataframe(o, hide_index=True, width="stretch")
            st.markdown("**Next morning: enter your exit price**")
            a, b, c_ = st.columns(3)
            cid = a.selectbox("Close trade #", list(op.id.astype(int)), key="bt_cid")
            sym_ = op[op.id == cid].symbol.iloc[0]
            px = b.number_input("Exit price", 0.0, 1000000.0, float(ltp.get(sym_, 0.0)), 0.05, key="bt_px")
            if c_.button("Save exit", key="bt_exit"):
                btst_close(j.index[j.id == cid][0], px, now_ist().strftime("%Y-%m-%d"))
                st.rerun()
        else:
            st.caption("No open BTST trades.")
        cl = j[j.status == "CLOSED"].copy()
        st.markdown(f"##### Closed BTST trades ({len(cl)})")
        if len(cl):
            for c_ in ("net", "gross", "costs", "r"):
                cl[c_] = pd.to_numeric(cl[c_], errors="coerce")
            m = st.columns(5)
            m[0].metric("Trades", len(cl))
            m[1].metric("Wins", int((cl.net > 0).sum()))
            m[2].metric("Losses", int((cl.net <= 0).sum()))
            m[3].metric("Win rate", f"{(cl.net > 0).mean() * 100:.0f}%")
            m[4].metric("Net P&L (Rs)", f"{cl.net.sum():,.0f}")
            st.dataframe(cl.sort_values("id", ascending=False), hide_index=True, width="stretch")
        # BTST vs intraday comparison (the two journals are kept separate)
        ij = st.session_state.journal
        ic = ij[ij.status != "OPEN"].copy()
        ic["net"] = pd.to_numeric(ic["net"], errors="coerce")
        comp = pd.DataFrame([
            {"Style": "Intraday", "Trades": len(ic), "Win rate %": round((ic.net > 0).mean() * 100) if len(ic) else 0,
             "Net P&L (Rs)": round(ic.net.sum()) if len(ic) else 0},
            {"Style": "BTST", "Trades": len(cl), "Win rate %": round((cl.net > 0).mean() * 100) if len(cl) else 0,
             "Net P&L (Rs)": round(cl.net.sum()) if len(cl) else 0}])
        st.markdown("##### BTST vs Intraday")
        st.dataframe(comp, hide_index=True, width="stretch")
        st.markdown("##### Keep your BTST journal safe")
        d1, d2 = st.columns(2)
        d1.download_button("Download BTST journal (CSV)", st.session_state.btst_journal.to_csv(index=False),
                           "btst_journal.csv", "text/csv", key="bt_dl")
        up = d2.file_uploader("Upload BTST journal (CSV)", type="csv", key="bt_up")
        if up is not None and st.button("Load this BTST file", key="bt_load"):
            st.session_state.btst_journal = btst_norm(pd.read_csv(up))
            btst_save()
            st.rerun()
        st.caption("Streamlit Cloud can reset saved files when the app restarts. Download the BTST journal after each trade.")


def btst_body():
    """Safety wrapper: if the whole BTST scan fails, show a clear message instead of crashing or printing junk."""
    try:
        _btst_body()
    except Exception as e:
        st.error(f"The BTST scan failed: {type(e).__name__}: {e}. Press Refresh BTST data in a minute. The Intraday tab is not affected.")


# ============================================================ EARLY BOUNCE (third tab)
# Finds stocks that have JUST started to bounce from a low or a pullback, with buying volume building up.
# This is the opposite timing of the Intraday tab (which finds stocks that already broke out).
# Uses the same 5-minute data as the Intraday tab (one shared download), plus free NSE daily files.
import io
import csv as _csv

NSE_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
          "Chrome/120.0 Safari/537.36")
NSE_ARCH = "https://nsearchives.nseindia.com"
_NSE_LOCK = threading.Lock()
_NSE_CACHE = {"deliv": None, "deliv_t": 0.0, "deals": {}, "deals_t": 0.0}  # filled on first use
DEALS_FILE = "eb_deals_seen.csv"  # remembers deal reports we saw, so "last 3 trading days" can build up over time


def _nse_get(url, timeout=8):
    """One NSE file download with a timeout. Returns text or None (never raises)."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": NSE_UA, "Accept": "text/csv,*/*"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status != 200:
                return None
            return r.read().decode("utf-8", "ignore")
    except Exception:
        return None


def _one_bhav(day):
    """Delivery % of every EQ stock on one trading day. Returns {symbol: pct} or None (holiday / unreachable)."""
    txt = _nse_get(f"{NSE_ARCH}/products/content/sec_bhavdata_full_{day.strftime('%d%m%Y')}.csv")
    if not txt:
        return None
    out = {}
    try:
        rd = _csv.reader(io.StringIO(txt))
        head = [h.strip().upper() for h in next(rd)]
        i_s, i_ser, i_d = head.index("SYMBOL"), head.index("SERIES"), head.index("DELIV_PER")
        for row in rd:
            if len(row) <= max(i_s, i_ser, i_d):
                continue
            if row[i_ser].strip() not in ("EQ", "BE", "BZ"):
                continue
            try:
                out[row[i_s].strip()] = float(row[i_d].strip())
            except ValueError:
                continue
    except Exception:
        return None
    return out or None


def get_delivery(upto_day):
    """{date: {symbol: delivery %}} for roughly the last 21 trading days before `upto_day` (exclusive).
    Cached for 4 hours. If NSE cannot be reached the result is empty and we retry after 10 minutes."""
    with _NSE_LOCK:
        c = _NSE_CACHE
        age = _time.time() - c["deliv_t"]
        if c["deliv"] is not None and age < (4 * 3600 if c["deliv"] else 600) and c.get("deliv_for") == upto_day:
            return c["deliv"]
    days, d = [], upto_day
    while len(days) < 34:  # about 34 weekdays back covers 21 trading days with holidays
        d = d - pd.Timedelta(days=1).to_pytimedelta()
        if d.weekday() < 5:
            days.append(d)
    res = {}
    try:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {dd: ex.submit(_one_bhav, dd) for dd in days}
            for dd, f in futs.items():
                try:
                    r = f.result(timeout=25)
                except Exception:
                    r = None
                if r:
                    res[dd] = r
    except Exception:
        res = {}
    with _NSE_LOCK:
        _NSE_CACHE.update(deliv=res, deliv_t=_time.time(), deliv_for=upto_day)
    return res


def _parse_deals(txt, kind):
    rows = []
    try:
        rd = _csv.reader(io.StringIO(txt))
        head = [h.strip().upper() for h in next(rd)]
        i_d, i_s, i_b, i_q = head.index("DATE"), head.index("SYMBOL"), head.index("BUY/SELL"), head.index("QUANTITY TRADED")
        for row in rd:
            if len(row) <= max(i_d, i_s, i_b, i_q):
                continue
            try:
                dt = datetime.strptime(row[i_d].strip().title(), "%d-%b-%Y").date()
                rows.append((dt.isoformat(), row[i_s].strip(), row[i_b].strip().upper(), float(row[i_q].replace(",", "")), kind))
            except Exception:
                continue
    except Exception:
        pass
    return rows


def get_deals():
    """Bulk and block deal reports. NSE only publishes the latest day as a file, so we read it, save it,
    and keep the last few days we have seen. Returns {symbol: {"block": (date, net_buy_qty), "bulk": (...)}}
    plus a flag telling whether NSE could be reached at all. Cached for 30 minutes."""
    with _NSE_LOCK:
        c = _NSE_CACHE
        if c["deals"] and _time.time() - c["deals_t"] < 1800:
            return c["deals"]
    rows, ok = [], False
    for nm, kind in (("bulk.csv", "bulk"), ("block.csv", "block")):
        txt = _nse_get(f"{NSE_ARCH}/content/equities/{nm}")
        if txt is not None:
            ok = True
            rows += _parse_deals(txt, kind)
    seen = []
    try:  # older reports we saved earlier (may be gone if the app restarted, that is fine)
        if os.path.exists(DEALS_FILE):
            with open(DEALS_FILE, newline="") as f:
                for r in _csv.reader(f):
                    if len(r) == 5:
                        seen.append((r[0], r[1], r[2], float(r[3]), r[4]))
    except Exception:
        seen = []
    allr = list({x for x in seen + rows})
    cutoff = (now_ist().date() - pd.Timedelta(days=8).to_pytimedelta()).isoformat()
    allr = [x for x in allr if x[0] >= cutoff]
    if rows:
        try:
            with open(DEALS_FILE, "w", newline="") as f:
                w = _csv.writer(f)
                for x in allr:
                    w.writerow(x)
        except Exception:
            pass
    out = {"_ok": ok or bool(allr), "_dates": sorted({x[0] for x in allr})}
    # keep only the last 3 trading days we know of
    keep = set(out["_dates"][-3:])
    agg = {}
    for dt, sym, bs, q, kind in allr:
        if dt not in keep:
            continue
        a = agg.setdefault((sym, kind, dt), 0.0)
        agg[(sym, kind, dt)] = a + (q if bs.startswith("B") else -q)
    for (sym, kind, dt), net in agg.items():
        if net > 0:  # net buying in that report, not just one BUY line among many SELL lines
            cur = out.setdefault(sym, {}).get(kind)
            if cur is None or dt > cur[0]:
                out[sym][kind] = (dt, net)
    with _NSE_LOCK:
        _NSE_CACHE.update(deals=out, deals_t=_time.time())
    return out


def _rsi(close, n=14):
    """Wilder RSI on a price series."""
    dlt = close.diff()
    up = dlt.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-dlt.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def _pivot_lows(low, k=2):
    """Index of every confirmed swing low (lower than k candles on each side)."""
    out = []
    for i in range(k, len(low) - k):
        if low[i] < min(low[i - k:i]) and low[i] <= min(low[i + 1:i + 1 + k]):
            out.append(i)
    return out


def eb_score(sym, d, P, ctx):
    """Score one stock 0-100 for the Early Bounce setup. Returns a dict (same column names the other tabs use,
    so the shared news box and the journal work), or None if the stock does not pass the filter / has too little data."""
    d = d.copy()
    d["date"] = d.index.date
    days = sorted(d["date"].unique())
    if len(days) < 6:
        return None
    D = days[-1]
    prior_days = days[-21:-1]
    t = d[d["date"] == D]
    pr = d[d["date"].isin(prior_days)]
    if len(t) < 6 or pr.empty:
        return None
    prev = pr[pr["date"] == prior_days[-1]]
    pc = float(prev.Close.iloc[-1])
    ltp = float(t.Close.iloc[-1])
    if pc <= 0 or ltp <= 0:
        return None
    # Same liquidity filter as the Intraday tab: price range and average daily volume
    avg_vol = float(pr.groupby("date").Volume.sum().mean())
    if not (P["pmin"] <= ltp <= P["pmax"]) or avg_vol < P["min_vol"]:
        return None

    n = len(t)
    o, h, l, c, v = (t[x].to_numpy(float) for x in ("Open", "High", "Low", "Close", "Volume"))
    chg = (ltp / pc - 1) * 100
    tags = []

    # ---------------- A. Bounce shape (30)
    dclose = d.groupby("date").Close.last()
    drop = 0.0
    if len(dclose) >= 6:  # fall over the last 3 to 5 sessions, measured up to yesterday
        drop = min((dclose.iloc[-2] / dclose.iloc[-5] - 1) * 100, (dclose.iloc[-2] / dclose.iloc[-6] - 1) * 100)
    p_fall_days = ramp(-drop, [0.5, 3.0], [0, 8])
    il = int(np.argmin(l))
    morning_drop = (h[:il + 1].max() - l[il]) / h[:il + 1].max() * 100 if il > 0 else 0.0
    p_fall_day = ramp(morning_drop, [0.3, 1.0], [0, 8]) if il <= n - 4 else 0.0  # the low must be a few candles old
    p_pull = max(p_fall_days, p_fall_day)

    piv = _pivot_lows(l, 2)
    hl = 0  # number of consecutive rising swing lows at the end
    for k in range(len(piv) - 1, 0, -1):
        if l[piv[k]] > l[piv[k - 1]]:
            hl += 1
        else:
            break
    p_hl = 10.0 if hl >= 2 else (5.0 if hl == 1 else 0.0)
    if hl >= 1:
        tags.append("Higher lows")

    typ = (t.High + t.Low + t.Close) / 3
    cumv = t.Volume.cumsum().replace(0, np.nan)
    vwap_s = ((typ * t.Volume).cumsum() / cumv).ffill()
    sma_all = d.Close.rolling(20).mean()
    sma_s = sma_all.iloc[-n:]
    best_age, best_name = None, None
    for nm, line in (("Reclaimed VWAP", vwap_s.to_numpy(float)), ("Above 20-avg", sma_s.to_numpy(float))):
        if np.isnan(line[-1]) or c[-1] <= line[-1]:
            continue
        below = [i for i in range(n) if not np.isnan(line[i]) and c[i] <= line[i]]
        if not below:
            continue
        age = n - 1 - below[-1]
        if best_age is None or age < best_age:
            best_age, best_name = age, nm
    p_reclaim = 0.0
    if best_age is not None and best_age <= 6:
        p_reclaim = 6.0 if best_age <= 3 else 4.0
        tags.append(best_name)
    rsi = _rsi(d.Close).to_numpy(float)
    r_now, r_2 = rsi[-1], rsi[-3]
    r_min = float(np.min(rsi[-12:]))
    p_rsi = 6.0 if (r_min < 45 and r_now > r_2 + 0.5) else (3.0 if (r_now > r_2 + 0.5 and r_now < 50) else 0.0)
    if p_rsi >= 6:
        tags.append("RSI turning up")
    # the pullback part is worth 8 of the 30 and shapes the label; higher lows 10, reclaim 6, RSI 6
    A = p_pull + p_hl + p_reclaim + p_rsi

    # ---------------- B. Volume accumulation (30)
    w = int(min(24, n))
    ww = slice(n - w, n)
    green = float(v[ww][c[ww] > o[ww]].sum())
    red = float(v[ww][c[ww] < o[ww]].sum())
    upx = (green / red) if red > 0 else (3.0 if green > 0 else 1.0)
    p_upvol = ramp(upx, [1.0, 1.5], [0, 12])
    clue_buyvol = upx >= 1.5
    # (v2) No "Buying volume" tag when today's volume is below 0.8x of normal for this time of day
    _cut = t.index[-1].time()
    _st = pr[pr.index.time <= _cut].groupby("date").Volume.sum()
    _typ = float(_st.mean()) if len(_st) else 0.0
    _vx = float(t.Volume.sum() / _typ) if _typ > 0 else 0.0
    low_vol = _typ > 0 and _vx < 0.8
    if low_vol:
        clue_buyvol = False
    if clue_buyvol:
        tags.append("Buying volume")
    sign = np.sign(np.diff(c, prepend=c[0]))
    obv = np.cumsum(sign * v)
    rng_ = np.where(h - l > 0, h - l, np.nan)
    ad = np.nancumsum(np.where(np.isnan(rng_), 0, ((c - l) - (h - c)) / rng_ * v))
    price_move = (c[-1] / c[n - w] - 1) * 100
    obv_up = (obv[-1] > obv[n - w]) and (np.polyfit(np.arange(w), obv[ww], 1)[0] > 0)
    ad_up = (ad[-1] > ad[n - w]) and (np.polyfit(np.arange(w), ad[ww], 1)[0] > 0)
    clue_obv = bool(obv_up or ad_up)
    if clue_obv and price_move < 1.0:
        p_obv, clue_obv = 9.0, True
        tags.append("OBV rising, price flat")
    elif clue_obv:
        p_obv = 4.0
        tags.append("OBV rising")
    else:
        p_obv = 0.0
    cut = t.index[-1].time()
    same_time = pr[pr.index.time <= cut].groupby("date").Volume.sum()
    typical = float(same_time.mean()) if len(same_time) else 0.0
    vx = float(t.Volume.sum() / typical) if typical > 0 else 0.0
    p_rv = ramp(vx, [0.8, 1.5], [0, 9])
    clue_rv = vx >= 1.5
    if clue_rv:
        tags.append("Volume above normal")
    B = p_upvol + p_obv + p_rv
    if not clue_buyvol:
        # Green-candle volume must beat red-candle volume. Without it, volume points are capped at 10 of 30
        # (total volume above normal alone can earn at most 10).
        B = min(B, 10.0)

    # ---------------- C. Not extended (15): 8 for the gain from the DAY LOW, 7 for being near support
    day_low = float(l.min())
    gain_low = (ltp / day_low - 1) * 100  # gain from the day's low %
    swing_ref = float(l[piv[-1]]) if piv else day_low
    gain_swing = (ltp / swing_ref - 1) * 100  # gain from the last swing low %
    if gain_low <= 1.0:
        p_chg = 8.0
    elif gain_low <= 1.5:
        p_chg = ramp(gain_low, [1.0, 1.5], [8, 0])
    else:
        p_chg = 0.0
        tags.append("Late")
    support = min(float(l.min()), float(prev.Low.min()))  # day low or yesterday's low, whichever is lower
    dist = (ltp - float(l.min())) / ltp * 100
    dist_sup = (ltp - support) / ltp * 100
    near = min(dist, dist_sup)
    p_sup = ramp(near, [1, 2, 3], [7, 5, 0])
    C = p_chg + p_sup

    # ---------------- D. Smart-money clues from published NSE data (15). Skipped silently if NSE is unreachable.
    deliv_txt = None
    p_del = 0.0
    clue_del = False
    dv = ctx.get("deliv") or {}
    if dv:
        ds = sorted(dd for dd in dv if dd < D)
        series = [(dd, dv[dd][sym]) for dd in ds if sym in dv[dd]]
        if len(series) >= 8:
            lastd, lastv = series[-1]
            avg20 = float(np.mean([x[1] for x in series[-21:-1]])) if len(series) > 1 else lastv
            ratio = lastv / avg20 if avg20 > 0 else 0
            if ratio > 1.0:
                p_del = ramp(ratio, [1.0, 1.3], [3, 6])
                clue_del = True
                tags.append("High delivery yesterday")
            deliv_txt = f"Delivery {lastv:.0f}% on {lastd.strftime('%d %b')} (20-day avg {avg20:.0f}%)"
    dl = ctx.get("deals") or {}
    p_deal = 0.0
    clue_deal = False
    deal_txt = None
    if dl.get("_ok"):
        e = dl.get(sym) or {}
        if "block" in e:
            p_deal, clue_deal = 9.0, True
            tags.append(f"Block deal buy ({datetime.fromisoformat(e['block'][0]).strftime('%d %b')})")
        elif "bulk" in e:
            p_deal, clue_deal = 5.0, True
            tags.append(f"Bulk deal buy ({datetime.fromisoformat(e['bulk'][0]).strftime('%d %b')})")
    Dp = p_del + p_deal
    miss = []
    if deliv_txt is None:
        miss.append("Delivery")
    if not dl.get("_ok"):
        miss.append("deal")
    data_note = ""
    if len(miss) == 2:
        data_note = "Delivery/deal data unavailable"
    elif miss:
        data_note = f"{miss[0]} data unavailable"

    # ---------------- E. Market support (10)
    nchg, nabove = ctx.get("nifty_chg"), ctx.get("nifty_above")
    E = 0.0
    if nchg is not None:
        E += 6.0 if nchg >= -0.2 else ramp(nchg, [-1, -0.2], [0, 6])
    if nabove:
        E += 4.0

    total = A + B + C + Dp + E

    # ---------------- Bounce age: minutes since the turn began (first higher low or first strong green candle after the low)
    turn_idx = None
    for p_ in piv:
        if p_ > il and l[p_] > l[il]:
            turn_idx = p_
            break
    for i_ in range(il + 1, n):
        rg = h[i_] - l[i_]
        body = c[i_] - o[i_]
        if rg > 0 and body > 0 and body / rg >= 0.6 and body / o[i_] * 100 >= 0.1:
            turn_idx = i_ if turn_idx is None else min(turn_idx, i_)
            break
    age_min, age_cat = None, ""
    if turn_idx is not None:
        age_min = max(0.0, (t.index[-1] - t.index[turn_idx]).total_seconds() / 60)
        if age_min < 15:
            age_cat = "Fresh (under 15 min)"
        elif age_min <= 30:
            age_cat = "Maturing (15 to 30 min)"
        else:
            age_cat = "Late (over 30 min)"
            total = max(0.0, total - 15.0)  # an old bounce is mostly over
        tags.insert(0, age_cat)
    if chg < -2.0:  # down more than 2% today
        total = max(0.0, total - 10.0)
        tags.append("Down day")
    if low_vol:  # weak evidence: volume under 0.8x of normal costs 15 points
        total = max(0.0, total - 15.0)
        tags.append("Low volume, weak evidence")
    if chg > 3:
        total = min(total, 35.0)  # already extended: it must not rank like an early bounce
    total = float(min(total, 100.0))
    # The 5 clues shown as a tick/cross checklist on each card. "X of 5" is the number of ticks.
    checks = [("Higher lows", hl >= 1),
              ("Reclaimed VWAP/20-avg", best_age is not None and best_age <= 6),
              ("Buying volume (green candle volume above red)", bool(clue_buyvol)),
              ("High delivery yesterday (above 20-day average)", bool(clue_del)),
              ("Bulk/block deal buy", bool(clue_deal))]
    clues = sum(1 for _, ok in checks if ok)

    # ---------------- "Setting up (before the turn)": near the low or support, buying volume rising, RSI under 40,
    # first higher low just forming. Watch only, no entry or target.
    g6, g_prev6 = float(v[-6:][c[-6:] > o[-6:]].sum()), float(v[-12:-6][c[-12:-6] > o[-12:-6]].sum()) if n >= 12 else 0.0
    forming = (il <= n - 3) and (float(l[il + 1:].min()) > l[il]) and hl <= 1 and gain_low <= 1.0
    near_sup = (ltp - support) / ltp * 100
    setup = bool(near_sup <= 1.0 and min(dist, near_sup) >= -1.0 and g6 > g_prev6 and upx >= 1.0 and r_now < 40 and forming)

    # ---------------- trade plan
    entry = float(h[-3:].max()) * 1.001  # just above the high of the last 3 candles
    entry = max(entry, ltp) if ltp > entry else entry
    if piv and hl >= 1:
        sw = float(l[piv[-1]])  # the latest higher low
    elif piv:
        sw = float(l[piv[-1]])
    else:
        sw = float(l[-12:].min())
    stop = sw * 0.999
    if stop >= entry:
        stop = float(l[-6:].min()) * 0.999
    risk = max(entry - stop, entry * 0.003)
    stop = entry - risk
    target = entry + 2 * risk
    qty = int(max(0, min(P["risk"] // risk, P["capital"] * P["lev"] // entry)))
    wide = (risk / entry * 100) > 2.0
    tight = (risk / entry * 100) < 0.5

    # The top tag is decided from the same checklist shown on the card, so it can never disagree with it.
    ck = dict(checks)
    hl_ok, rc_ok, bv_ok = ck["Higher lows"], ck["Reclaimed VWAP/20-avg"], ck["Buying volume (green candle volume above red)"]
    if hl_ok and rc_ok and bv_ok:
        label = "Early bounce"
    elif hl_ok or rc_ok:
        label = "Bounce shape"
    elif bv_ok:
        label = "Buying volume"
    else:
        label = "Watchlist"
    return {
        "Symbol": sym, "Side": "LONG", "LTP": round(ltp, 2), "Chg %": round(chg, 2), "VolX": round(vx, 2),
        "Score": round(total, 1), "Label": label,
        "Bounce": round(A, 1), "Volume": round(B, 1), "NotExt": round(C, 1), "Clues": round(Dp, 1), "Market": round(E, 1),
        "Entry": round(entry, 2), "Stop": round(stop, 2), "Target": round(target, 2), "Qty": qty,
        "Risk/sh": round(risk, 2), "Wide": wide, "Tight": tight, "checks": checks, "_last": t.index[-1],
        "PrevClose": round(pc, 2), "PrevDate": prior_days[-1].strftime("%a %d %b"),
        "tags": tags, "nclues": clues, "data_note": data_note, "deliv_txt": deliv_txt or "",
        "UpVol": round(upx, 2), "Hl": hl,
        "GainLow": round(gain_low, 2), "GainSwing": round(gain_swing, 2),
        "AgeMin": age_min, "AgeCat": age_cat, "LastTime": t.index[-1].strftime("%H:%M"),
        "Setup": setup, "RSI": round(float(r_now), 1), "NearSup": round(float(near_sup), 2),
    }


def eb_body():
    """The whole Early Bounce tab. Wrapped so a failure shows a message and never breaks the other tabs."""
    st.markdown('<div class="note">Early Bounce looks for stocks that have <b>just started</b> to turn up from a low, '
                'before they become big moves. Stocks already up more than 3% today score low here.</div>', unsafe_allow_html=True)
    with st.expander("ℹ️ How Early Bounce works", expanded=False):
        st.markdown("""
Each stock gets up to **100 points** from 5-minute and daily data:
- **Bounce shape (30):** it fell in the last 3 to 5 days or dropped earlier today (8), made higher lows on the 5-minute chart (10, full points for 2 or more), just moved back above VWAP or the 20-candle average in the last 6 candles (6), and RSI(14) is turning up from below 45 (6).
- **Volume build-up (30):** volume on green candles is higher than on red candles over the last 12 to 24 candles (12, full points at 1.5x or more), On-Balance Volume or the Accumulation/Distribution line is rising while price is flat (9), and today's volume is above normal for this time of day (9, full points at 1.5x).
- **Not extended (15):** measured from the day's low. A gain of 1% or less from the day low gets full points (8), fewer from 1% to 1.5%, none above 1.5% (tag "Late"). Price within 2% of today's low or yesterday's low (7). A stock up more than 3% on the day is still capped low.
- **Bounce age:** minutes since the turn began (first higher low or first strong green candle after the low). Fresh is under 15 min, Maturing 15 to 30 min, Late over 30 min (minus 15 points). When scores are close, fresh bounces are listed first.
- **Cards need at least 2 of the 5 clues ticked.** Volume points are based on green-candle volume against red-candle volume; without the Buying volume tick, volume points are capped at 10 of 30. Down more than 2% today: minus 10 and tag "Down day". A negative headline in the last 24 hours (management change, regulatory/probe, downgrade): minus 10 and tag "Negative news, be careful".
- **Setting up (before the turn):** a watchlist above the cards of stocks near the day low or support with buying volume rising, RSI under 40 and a first higher low forming. Watch only: no entry or target.
- **Smart-money clues (15):** yesterday's delivery % above its 20-day average (up to 6), and a bulk or block deal where buyers outweighed sellers in the last 3 trading days we know of (bulk 5, block 9). If NSE cannot be reached these parts are skipped and the card says so.
- **Market support (10):** Nifty 50 flat or up today (6) and above its 20-day average (4). A red banner shows if Nifty is down more than 1%.

**Trade plan:** entry just above the high of the last 3 candles, stop just below the latest higher low, target 2 times the risk. If the stop is more than 2% from the entry you will see "Wide stop, reduce size".

**Best used between 9:45 AM and 2:30 PM IST.**
""")
        st.markdown("**These are clues, not proof. FII/DII and big-player buying cannot be seen live. Bulk and block deals are published after market hours, "
                    "and delivery data is from the previous day. A bounce can fail, so always use the stop-loss.**")

    n_ = now_ist()
    if not (n_.weekday() < 5 and dtime(9, 45) <= n_.time() <= dtime(14, 30)):
        st.markdown('<div class="note">Outside the best time (9:45 AM to 2:30 PM IST on market days). '
                    'You are looking at the last session as a review. Early Bounce needs live candles to be useful.</div>',
                    unsafe_allow_html=True)

    with st.spinner("Getting prices (first load takes a little while)..."):
        try:
            data = fetch(symbols)
        except Exception as e:
            data = {}
            st.error(f"Could not get prices: {e}")
    if not data:
        st.warning("No price data came back from Yahoo Finance. Press Refresh now in a minute.")
        return
    last_day = max(d.index[-1] for d in data.values()).date()

    # NSE files and Nifty. Every part is optional: if it fails we carry on without it.
    ctx = {}
    try:
        ctx["deliv"] = get_delivery(last_day)
    except Exception:
        ctx["deliv"] = {}
    try:
        ctx["deals"] = get_deals()
    except Exception:
        ctx["deals"] = {}
    try:
        nf = fetch_nifty()
        nc = nf.Close.to_numpy(float)
        ctx["nifty_chg"] = float((nc[-1] / nc[-2] - 1) * 100)
        ctx["nifty_above"] = bool(nc[-1] > float(np.mean(nc[-20:])))
    except Exception:
        ctx["nifty_chg"], ctx["nifty_above"] = None, False
    if ctx["nifty_chg"] is not None and ctx["nifty_chg"] < -1:
        st.markdown(f'<div class="warn">Warning: Nifty 50 is down {ctx["nifty_chg"]:.1f}% today. Bounces fail more often on a falling market.</div>',
                    unsafe_allow_html=True)

    rows, skipped = [], []
    for sym, d in data.items():
        try:
            r = eb_score(sym, d, P, ctx)
            if r:
                rows.append(r)
            else:
                skipped.append(sym)
        except Exception:
            skipped.append(sym)  # a bad stock is skipped, the scan continues
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("Score", ascending=False).reset_index(drop=True)

    if not len(df):
        st.info("No stock passed the basic filter. Try lowering the volume filter or widening the price range." if not ps_on
                else "No stocks match this price range. Try a higher maximum price.")
        return

    # Negative news check (last 24 hours): minus 10 points and a tag. Only the stocks that could reach the cards are checked,
    # and the check repeats until every card is checked, so a penalised stock is replaced by the next one (also checked).
    NEG_TAGS = ("Management change", "Regulatory/Fraud/Probe", "Downgrade")
    neg = {}

    def _check_news(syms):
        def one(sy):
            try:
                return any(x["tag"] in NEG_TAGS and x["age_h"] <= 24 for x in get_news(sy))
            except Exception:
                return False
        try:
            with ThreadPoolExecutor(max_workers=5) as ex:
                futs = {sy: ex.submit(one, sy) for sy in syms}
                for sy, f in futs.items():
                    try:
                        neg[sy] = bool(f.result(timeout=10))
                    except Exception:
                        neg[sy] = False
        except Exception:
            for sy in syms:
                neg.setdefault(sy, False)

    def _adjust(d0):
        d1 = d0.copy()
        d1["Score"] = [max(0.0, sc - 10.0) if neg.get(sy) else sc for sy, sc in zip(d1.Symbol, d1.Score)]
        d1["tags"] = [tg + ["Negative news, be careful"] if neg.get(sy) else tg for sy, tg in zip(d1.Symbol, d1.tags)]
        # Fresh bounces first when scores are close (within about 3 points): small bonus used for ordering only.
        d1["_rank"] = d1.Score + d1.AgeCat.map(lambda x: 3.0 if x.startswith("Fresh") else (1.5 if x.startswith("Maturing") else 0.0))
        return d1.sort_values("_rank", ascending=False).reset_index(drop=True)

    def _passing(d1):
        # A stock needs at least 2 of the 5 clues ticked to appear as a card.
        return d1[(d1.Score >= eb_min) & (d1.nclues >= 2)].head(10)

    d_adj = _adjust(df)
    for _ in range(10):
        cand = _passing(d_adj)
        if not len(cand):
            cand = d_adj[d_adj.nclues >= 2].sort_values("Score", ascending=False).head(3)
        need = [sy for sy in cand.Symbol if sy not in neg]
        if not need:
            break
        _check_news(need)
        d_adj = _adjust(df)
    df = d_adj

    good_n = len(_passing(df)) if len(df) else 0
    c = st.columns(4)
    for col, val, lab in zip(c, [len(data), len(df), int(((df.Score >= eb_min) & (df.nclues >= 2)).sum()), now_ist().strftime("%H:%M:%S")],
                             ["Stocks scanned", "Passed basic filter", f"Score {eb_min}+ and 2+ clues", "Last updated (IST)"]):
        col.markdown(f'<div class="kpi"><b>{val}</b><span>{lab.upper()}</span></div>', unsafe_allow_html=True)
    if ps_on:
        st.markdown(f"**Price screen ON: Rs {ps_min:,.0f} to Rs {ps_max:,.0f}**")

    good = _passing(df)
    ref_only = False
    if len(good):
        top = good
    else:
        top = df[df.nclues >= 2].sort_values("Score", ascending=False).head(3)
        ref_only = True
        if len(top):
            st.markdown('<div class="warn">Nothing reached your minimum score with at least 2 clues. Showing the top 3 <b>for reference only</b>.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="warn">No stock has at least 2 of the 5 clues right now, so there are no cards. '
                        'See the Setting up list below.</div>', unsafe_allow_html=True)
    # ---- Setting up (before the turn): watchlist only, no entry or target, not tradable here
    st.markdown("##### Setting up (before the turn)")
    wl_df = df[(df.Setup) & (~df.Symbol.isin(set(top.Symbol)))].sort_values("RSI").head(10)
    if len(wl_df):
        st.markdown('<div class="note"><b>Watch, not a trade yet.</b> Near the day low or support, buying volume rising, RSI under 40, '
                    'first higher low just forming. No entry or target is given.</div>', unsafe_allow_html=True)
        wrows = "".join(
            f'<tr><td><b>{_html.escape(w.Symbol)}</b></td><td>{w.LTP:.2f}</td><td>{w.GainLow:+.2f}%</td><td>{w.NearSup:.2f}%</td>'
            f'<td>{w.RSI:.0f}</td><td>{w.UpVol:.1f}x</td><td>{w.LastTime}</td><td>Watch, not a trade yet</td></tr>'
            for w in wl_df.itertuples())
        st.markdown('<table style="width:100%;font-size:13px"><tr><th align="left">Stock</th><th align="left">Price</th>'
                    '<th align="left">From day low</th><th align="left">Above support</th><th align="left">RSI</th>'
                    '<th align="left">Green/red volume</th><th align="left">Latest candle</th><th align="left"></th></tr>'
                    + wrows + '</table>', unsafe_allow_html=True)
    else:
        st.caption("No stock is setting up right now.")
    why = why_map(top, data, "intraday")
    cols = st.columns(3)
    for idx, (_, r) in enumerate(top.iterrows()):
        age_txt = f"{r.AgeMin:.0f} min" if r.AgeMin is not None and r.AgeMin == r.AgeMin else "not turned yet"
        chips = "".join(f"<span>{nm} {v:.0f}/{mx}</span>" for nm, v, mx in
                        [("Bounce", r.Bounce, 30), ("Volume", r.Volume, 30), ("Not extended", r.NotExt, 15),
                         ("Delivery/deals", r.Clues, 15), ("Market", r.Market, 10)])
        tagh = "".join(f'<span class="pill label" style="margin:2px 4px 2px 0">{_html.escape(tg)}</span>' for tg in r.tags) \
            or '<span class="sub">No bounce tags yet</span>'
        refp = '<span class="pill label">For reference only</span>' if ref_only else ""
        wide = '<div class="warn">Wide stop, reduce size</div>' if r.Wide else ""
        if r.Tight:
            wide += '<div class="warn">Very tight stop, may get hit by normal noise</div>'
        checklist = "".join(f'<div class="sub">{"✅" if ok else "❌"} {nm}</div>' for nm, ok in r.checks)
        extra = f'<div class="sub">{_html.escape(r.deliv_txt)}</div>' if r.deliv_txt else ""
        note = f'<div class="sub">{_html.escape(r.data_note)}</div>' if r.data_note else ""
        # Built as one line with no blank lines or indents: Streamlit would show indented lines as code.
        html = "".join([
            f'<div class="pick long"><h3>#{idx + 1} {r.Symbol}<span class="pill score">{r.Score:.0f}/100</span>{refp}</h3>',
            f'<div class="bar"><i style="width:{min(r.Score, 100):.0f}%"></i></div>',
            f'<div class="sub"><span class="pill label" style="margin-left:0">{r.Label}</span></div>',
            f'<div class="grid"><div>Price<b>{r.LTP:.2f}</b></div><div>Change<b>{r["Chg %"]:+.2f}%</b></div><div>Volume<b>{r.VolX:.1f}x</b></div>',
            f'<div>Entry<b>{r.Entry:.2f}</b></div><div>Stop<b>{r.Stop:.2f}</b></div><div>Target<b>{r.Target:.2f}</b></div></div>',
            f'<div class="sub">Shares for Rs {eb_risk:,} risk: <b>{int(r.Qty)}</b> (risk Rs {r["Risk/sh"]:.2f} per share, reward 2x)</div>',
            wide,
            f'<div class="sub">Prev close: {r.PrevClose:.2f} ({r.PrevDate})</div>',
            f'<div class="sub">Gain from day low: {r.GainLow:.2f}% | Bounce age: {age_txt}</div>',
            f'<div class="sub">Latest candle: {r.LastTime}</div>',
            f'<div>{tagh}</div>',
            f'<div class="sub"><b>Accumulation clues: {int(r.nclues)} of 5 present</b> (possible signs only, not proof)</div>',
            checklist,
            extra, note,
            f'<div class="chips">{chips}</div>', why.get(r.Symbol, ""), '</div>'])
        with cols[idx % 3]:
            st.markdown(html, unsafe_allow_html=True)
            if st.button("Paper trade this", key=f"eb_{r.Symbol}_{idx}"):
                j = st.session_state.journal
                if len(j[(j.symbol == r.Symbol) & (j.status == "OPEN")]):
                    st.warning("Already open.")
                elif int(r.Qty) < 1:
                    st.warning("Quantity is 0 with your risk and capital settings.")
                else:
                    add_trade(r.to_dict(), "Early Bounce", "")
                    st.success("Saved with setup Early Bounce. See Intraday tab, Paper trades.")
    st.caption("Score is for ranking only. It is not a chance of winning. If price is already above the entry level, entry is the current price.")
    with st.expander("All scores"):
        show = ["Symbol", "Score", "Label", "LTP", "Chg %", "VolX", "Bounce", "Volume", "NotExt", "Clues", "Market", "nclues"]
        st.dataframe(df[show].rename(columns={"nclues": "Clues present"}), hide_index=True, width="stretch")
        if skipped:
            st.write(f"Skipped (filter or missing data): {', '.join(skipped)}")
    why_notes()


def eb_safe():
    try:
        eb_body()
    except Exception as e:
        st.error(f"The Early Bounce scan failed: {type(e).__name__}: {e}. Press Refresh now in a minute. The other tabs are not affected.")



# ============================================================ SWING TAB (fourth tab)
# Finds stocks in an uptrend that pulled back to support on lower volume and are turning up again.
# Slower trades (3 to 10 trading days), checked once a day after 3:30 PM IST. Daily candles only.
# Everything in this section is new. Nothing above it is changed, so the other three tabs keep working.
SWING_JOURNAL = "swing_journal.csv"
SWING_COLS = ["id", "date", "symbol", "entry", "stop", "target", "target2", "qty", "score", "status", "exit",
              "exit_date", "gross", "costs", "net", "r", "days", "label", "note"]


@st.cache_data(ttl=4 * 3600, show_spinner=False)
def fetch_swing_daily(symbols):
    """Daily candles for the Swing tab, cached for 4 hours (the tab is used once a day).
    One year is downloaded so the 52-week high is a real 52-week high; the setup itself only looks at
    the last 6 months. A bad batch or a bad symbol is skipped, never a crash."""
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tick = [s + ".NS" for s in part]
        try:
            raw = yf.download(tick, period="1y", interval="1d", group_by="ticker",
                              auto_adjust=False, progress=False, threads=True)
        except Exception:
            continue
        for s, t in zip(part, tick):
            try:
                d = clean(raw, t, len(tick) > 1)
                if d is None:
                    continue
                d = d.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                d["Volume"] = d["Volume"].fillna(0)
                if len(d) > 70:
                    out[s] = d
            except Exception:
                continue
    return out


@st.cache_data(ttl=4 * 3600, show_spinner=False)
def fetch_swing_nifty():
    """Nifty 50 daily candles for the market-trend points. Returns None if Yahoo fails."""
    try:
        raw = yf.download("^NSEI", period="1y", interval="1d", auto_adjust=False, progress=False)
        d = clean(raw, "^NSEI", False)
        if d is None or len(d) < 55:
            return None
        return d
    except Exception:
        return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def result_soon(sym, today_str, days=7):
    """Results (earnings) date check for the Swing tab: is it inside the next 7 days?
    Returns a dict: known = False when Yahoo has no date for this stock (common for NSE names).
    Never raises."""
    try:
        cal = yf.Ticker(sym + ".NS").calendar
        dates = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
        today = pd.Timestamp(today_str).date()
        end = today + pd.Timedelta(days=days).to_pytimedelta()
        ds = []
        for x in dates or []:
            try:
                ds.append(pd.Timestamp(x).date())
            except Exception:
                continue
        if not ds:
            return {"known": False, "date": "", "within": False}
        future = sorted(x for x in ds if x >= today)
        nxt = future[0] if future else sorted(ds)[-1]
        return {"known": True, "date": nxt.strftime("%d %b %Y"), "within": bool(today <= nxt <= end)}
    except Exception:
        return {"known": False, "date": "", "within": False}


# ---- Swing journal (its own file, separate from the intraday journal and the BTST journal)
def swing_norm(df):
    for c_ in SWING_COLS:
        if c_ not in df.columns:
            df[c_] = np.nan
    df = df[SWING_COLS].copy()
    for c_ in ("date", "symbol", "status", "exit_date", "label", "note"):
        df[c_] = df[c_].fillna("").astype(str)
    for c_ in ("id", "entry", "stop", "target", "target2", "qty", "score", "exit", "gross", "costs", "net", "r", "days"):
        df[c_] = pd.to_numeric(df[c_], errors="coerce")
    return df


def swing_load():
    if os.path.exists(SWING_JOURNAL):
        try:
            return swing_norm(pd.read_csv(SWING_JOURNAL))
        except Exception:
            pass
    return swing_norm(pd.DataFrame(columns=SWING_COLS))


def swing_save():
    try:
        st.session_state.swing_journal.to_csv(SWING_JOURNAL, index=False)
    except Exception:
        pass


def swing_add(r):
    j = st.session_state.swing_journal
    nid = int(pd.to_numeric(j["id"], errors="coerce").max() + 1) if len(j) else 1
    new = {"id": nid, "date": r["_date"], "symbol": r["Symbol"], "entry": r["Entry"], "stop": r["Stop"],
           "target": r["T1"], "target2": (r["T2"] if r.get("T2") is not None else np.nan), "qty": r["Qty"],
           "score": r["Score"], "status": "OPEN", "label": r.get("Label", "Swing")}
    st.session_state.swing_journal = swing_norm(pd.concat([j, pd.DataFrame([new])], ignore_index=True))
    swing_save()


def swing_close(i, price, exit_date):
    """Close a swing trade with the exit price and exit date the owner types in."""
    j = st.session_state.swing_journal
    r = j.loc[i]
    q = float(r.qty) if pd.notna(r.qty) else 0.0
    gross = (price - float(r.entry)) * q
    costs = 2 * cfg["flat"] + cfg["pct"] / 100 * (float(r.entry) + price) * q
    risk = (float(r.entry) - float(r.stop)) * q
    held = 0
    try:
        held = int(np.busday_count(pd.Timestamp(r.date).date(), pd.Timestamp(exit_date).date()))
    except Exception:
        held = 0
    j.loc[i, ["status", "exit", "exit_date"]] = ["CLOSED", round(price, 2), str(exit_date)]
    j.loc[i, ["gross", "costs", "net"]] = [round(gross, 2), round(costs, 2), round(gross - costs, 2)]
    j.loc[i, "r"] = round((gross - costs) / risk, 2) if risk > 0 else np.nan
    j.loc[i, "days"] = held
    st.session_state.swing_journal = j
    swing_save()


def swing_score(sym, d, P, ctx):
    """Score one stock 0-100 for the Swing setup on daily candles.
    Returns a dict (same column names as the other tabs, so the shared news box and journal work),
    or None when the stock fails the price / liquidity filter or has too little data."""
    d = d.copy()
    if len(d) < 70:
        return None
    o, h, l, c, v = (d[x].to_numpy(float) for x in ("Open", "High", "Low", "Close", "Volume"))
    close = float(c[-1])
    if close <= 0:
        return None
    avg20v = float(np.mean(v[-21:-1]))
    if not (P["pmin"] <= close <= P["pmax"]) or avg20v < P["min_vol"]:
        return None

    sma20 = float(np.mean(c[-20:]))
    sma50 = float(np.mean(c[-50:]))
    sma50_prev = float(np.mean(c[-60:-10]))   # the 50-day average 10 sessions ago (is it sloping up?)
    tags = []

    # ---------------- A. Uptrend (25)
    above50 = close > sma50
    slope_up = sma50 > sma50_prev
    p_above = (10.0 if slope_up else 6.0) if above50 else 0.0
    p_20_50 = 8.0 if sma20 > sma50 else 0.0
    high52 = float(np.max(h[-250:]))          # 52-week high (we download one year of daily candles)
    from_high = (high52 - close) / high52 * 100 if high52 > 0 else 99.0
    p_near_high = float(np.interp(from_high, [0, 10, 25, 40], [7, 7, 2, 0]))
    A = p_above + p_20_50 + p_near_high
    if above50 and p_20_50 > 0:
        tags.append("Uptrend")

    # ---------------- B. Healthy pullback (25)
    # The recent swing high: the highest high of the last 10 completed sessions (yesterday and back).
    n = len(h)
    win_hi = h[n - 11:n - 1]
    if len(win_hi) < 5:
        return None
    sh_idx = (n - 11) + int(np.argmax(win_hi))
    swing_high = float(h[sh_idx])
    pull_days = (n - 1) - sh_idx              # sessions from the swing high to today
    pull_pct = (close / swing_high - 1) * 100  # negative when it has pulled back
    depth = -pull_pct
    p_pull = 0.0
    if 3.0 <= depth <= 10.0 and 3 <= pull_days <= 10:
        if depth < 4.0:
            p_pull = float(np.interp(depth, [3, 4], [6, 10]))
        elif depth <= 8.0:
            p_pull = 10.0
        else:
            p_pull = float(np.interp(depth, [8, 10], [10, 6]))
    # Pullback volume: average volume from the swing high to yesterday, against the 20-day average.
    pb_vol = float(np.mean(v[sh_idx:n - 1])) if sh_idx < n - 1 else avg20v
    vol_ratio = pb_vol / avg20v if avg20v > 0 else 1.0
    p_vol = float(np.interp(vol_ratio, [0.6, 0.8, 1.0, 1.3], [8, 8, 3, 0]))
    # Near support: only a level at or below the price is support (a level up to 1% above the price still
    # counts as support). A level above that is resistance overhead, so it is labelled and never counted.
    piv = _pivot_lows(l, 2)
    levels = [("20-day average", sma20), ("50-day average", sma50)]
    if piv:
        levels.append(("previous swing low", float(l[piv[-1]])))
    below = [(nm, lv) for nm, lv in levels if lv <= close * 1.01]
    overhead = [(nm, lv) for nm, lv in levels if lv > close * 1.01]
    near = [(nm, lv) for nm, lv in below if lv >= close * 0.98]
    p_sup = 7.0 if near else 0.0
    if near:
        support_txt = " and ".join(f"{nm} {lv:.2f}" for nm, lv in near[:2])
    elif below:
        nm0, lv0 = max(below, key=lambda x: x[1])
        support_txt = (f"none within 2% below the price (nearest {nm0} {lv0:.2f}, "
                       f"{(close - lv0) / close * 100:.1f}% below)")
    else:
        support_txt = "no support level below the price"
    overhead_txt = ""
    if overhead:
        nm0, lv0 = min(overhead, key=lambda x: x[1])
        overhead_txt = (f"Resistance overhead: {nm0} {lv0:.2f} ({(lv0 / close - 1) * 100:+.2f}% above the price), "
                        f"so it does not count as support")
        tags.append("Resistance overhead")
    B = p_pull + p_vol + p_sup
    if p_vol >= 6:
        tags.append("Low-volume pullback")
    if any(nm == "20-day average" for nm, _ in near):
        tags.append("Pullback to 20-day avg")
    elif near:
        tags.append("At support")

    # ---------------- Trade plan (built before D, because the stop distance is part of the score)
    entry = float(h[-1]) * 1.001                 # just above the latest candle's high, to confirm the turn
    pull_low = float(np.min(l[-10:]))            # lowest low of the last 5 to 10 sessions
    stop = pull_low * 0.999                      # just below the pullback low
    if stop >= entry:
        stop = float(np.min(l[-5:])) * 0.999
    if stop >= entry:
        stop = entry * 0.99
    risk = entry - stop
    t1 = entry + 2 * risk                        # Target 1 = 2 times the risk
    t2 = swing_high                              # Target 2 = the previous swing high, shown with its real room
    room_pct = (t2 - entry) / entry * 100 if entry > 0 else 0.0
    if t2 >= entry + 1.5 * risk:
        t2_txt = f"Target 2: {t2:.2f} ({room_pct:+.1f}% from entry)"
    else:
        t2_txt = (f"Limited room to target: previous swing high {t2:.2f} ({room_pct:+.1f}% from entry, "
                  f"less than 1.5 times the risk)")
    qty = int(max(0, min(P["risk"] // risk if risk > 0 else 0, P["capital"] * P["lev"] // entry)))

    # ---------------- C. Turn up confirmed (25)
    rsi = _rsi(d.Close).to_numpy(float)
    r_now, r_prev = float(rsi[-1]), float(rsi[-2])
    rng = float(h[-1] - l[-1])
    body = float(c[-1] - o[-1])
    green = body > 0
    strong_body = rng > 0 and green and (body / rng) >= 0.5 and close >= float(l[-1] + 0.6 * rng)
    if green and close > float(h[-2]):
        p_turn, turn_txt = 10.0, "green candle closing above yesterday's high"
    elif green and close > float(c[-2]) and strong_body:
        p_turn, turn_txt = 6.0, "strong green candle above yesterday's close"
    else:
        p_turn, turn_txt = 0.0, "no turn-up candle yet"
    vol_up = float(v[-1]) > float(v[-2])
    p_tvol = 7.0 if (vol_up and float(v[-2]) > 0 and float(v[-1]) / float(v[-2]) >= 1.2) else (5.0 if vol_up else 0.0)
    if r_now > r_prev and 40 <= r_now <= 60:
        p_rsi = 8.0
    elif r_now > r_prev:
        p_rsi = 5.0
    else:
        p_rsi = 0.0
    weak_vol = bool(avg20v > 0 and float(v[-1]) < 0.7 * avg20v)   # a turn on almost no volume is not a turn
    if weak_vol:
        p_turn = min(p_turn, 5.0)                # at most half of the turn-up points
        turn_txt += f", but on weak volume ({float(v[-1]) / avg20v:.2f}x the 20-day average)"
    turn_ok = bool(p_turn > 0 and not weak_vol)
    C = p_turn + p_tvol + p_rsi
    if p_turn > 0 and weak_vol:
        tags.append("Weak-volume turn")
    elif p_turn > 0 and p_tvol > 0:
        tags.append("Turn up confirmed")

    # ---------------- D. Not extended and not risky (15)
    ext = (close / sma20 - 1) * 100
    p_ext = float(np.interp(ext, [4, 8], [6, 0]))     # no more than 4% above the 20-day average
    risk_pct = risk / entry * 100 if entry > 0 else 99.0
    p_stop = 6.0 if risk_pct <= 6.0 else 0.0
    wide = risk_pct > 6.0                             # "Wide stop, reduce size"
    gap = False
    for i in range(max(1, n - 5), n):
        if float(o[i]) < float(c[i - 1]) * 0.98:      # a gap down of more than 2%
            gap = True
    p_gap = 0.0 if gap else 3.0
    D = p_ext + p_stop + p_gap

    # ---------------- E. Market support (10)
    E = 10.0 if ctx.get("nifty_above50") else 0.0

    total = float(min(A + B + C + D + E, 100.0))

    # The 5 ticks shown on each card. "X of 5" is counted from this same list, so it always matches.
    checks = [("Above 50-day average", bool(above50)),
              ("Pullback on low volume", bool(vol_ratio < 1.0)),
              ("Near support", bool(near)),
              ("Turn-up candle", bool(turn_ok)),
              ("Nifty trend OK", bool(ctx.get("nifty_above50")))]
    ticks = sum(1 for _, ok in checks if ok)

    if above50 and p_20_50 > 0 and p_pull >= 6 and turn_ok and near:
        label = "Swing setup"
    elif above50 and p_pull >= 6:
        label = "Pullback in uptrend"
    elif above50:
        label = "Uptrend, no turn yet"
    else:
        label = "Watchlist"

    chg_now = (close / float(c[-2]) - 1) * 100 if float(c[-2]) > 0 else 0.0
    if abs(chg_now) >= 4.0:
        tags.append("Big move today, check the news")

    return {"Symbol": sym, "Side": "LONG", "Close": round(close, 2),
            "Chg %": round(chg_now, 2),
            "VolX": round(float(v[-1]) / avg20v, 2) if avg20v > 0 else 0.0,
            "Score": round(total, 1), "Label": label, "tags": tags, "checks": checks, "ticks": ticks,
            "T2Txt": t2_txt, "Overhead": overhead_txt, "TurnOK": turn_ok, "WeakVol": weak_vol,
            "Up": round(A, 1), "Pull": round(B, 1), "Turn": round(C, 1), "Risk": round(D, 1), "Market": round(E, 1),
            "Entry": round(entry, 2), "Stop": round(stop, 2), "T1": round(t1, 2),
            "T2": (round(t2, 2) if t2 is not None else None), "Risk/sh": round(risk, 2),
            "RiskPct": round(risk_pct, 2), "Qty": qty, "Wide": wide,
            "Support": support_txt, "NearSup": bool(near), "PullPct": round(pull_pct, 2), "PullDays": int(pull_days),
            "Depth": round(depth, 2), "FromHigh": round(from_high, 1), "Ext": round(ext, 2),
            "RSI": round(r_now, 1), "TurnTxt": turn_txt, "VolRatio": round(vol_ratio, 2), "Gap": gap,
            "Sma20": round(sma20, 2), "Sma50": round(sma50, 2), "SwingHigh": round(swing_high, 2),
            "PullLow": round(pull_low, 2), "PrevClose": round(float(c[-2]), 2),
            "PrevDate": d.index[-2].strftime("%a %d %b"), "_date": d.index[-1].strftime("%Y-%m-%d")}


def swing_body():
    """The whole Swing tab. Wrapped by swing_safe() so a failure here can never break the other tabs."""
    st.markdown('<div class="note">Swing looks for stocks in an <b>uptrend</b> that pulled back to support on '
                '<b>lower volume</b> and are <b>turning up again</b>. Hold 3 to 10 trading days. Best checked once a day '
                'after 3:30 PM IST.</div>', unsafe_allow_html=True)
    with st.expander("ℹ️ How the Swing score works", expanded=False):
        st.markdown("""
Every stock gets up to **100 points** from daily candles:
- **Uptrend (25):** price above the 50-day average (10, full points when the 50-day average is also sloping up), the 20-day average above the 50-day average (8), and price within 25% of its 52-week high (7, more when closer).
- **Healthy pullback (25):** it fell 3% to 10% from its recent swing high over the last 3 to 10 sessions (10), the average volume during that pullback was below the 20-day average (8, full points below 80%), and price is within 2% **below** the 20-day average, the 50-day average or a previous swing low (7). A level above the price is shown as resistance overhead and does not count.
- **Turn up confirmed (25):** the latest candle is green and closes above yesterday's high (10, or 6 for a strong green body above yesterday's close), its volume is higher than yesterday's (7), and RSI(14) is turning up, best from the 40 to 50 zone (8). If the latest volume is below 0.7x the 20-day average the turn-up gets at most half its points, the tag becomes "Weak-volume turn" and the turn-up tick stays a cross.
- **Not extended and not risky (15):** no more than 4% above the 20-day average (6), the stop is no wider than 6% of the entry (6, otherwise you see "Wide stop, reduce size"), and no gap down of more than 2% in the last 5 sessions (3).
- **Market support (10):** Nifty 50 is above its 50-day average. If not, 0 points and a red banner.

A card is only shown when it has **at least 3 of the 5 ticks** (above 50-day average, pullback on low volume, near support, turn-up candle, Nifty trend OK) and reaches your minimum score. If nothing qualifies you get "No good swing setup today. Waiting is also a trade."

**Trade plan:** entry just above the latest candle's high, stop just below the pullback low (the lowest low of the last 10 sessions), Target 1 = 2 times the risk, Target 2 = the previous swing high, shown with its real price and the room from entry; if that room is less than 1.5 times the risk you see "Limited room to target".

**Holding plan:** review in 3 to 10 trading days. Exit if the stop is hit on a closing basis, or if price closes below the 20-day average two days in a row.
""")
    st.markdown('<div class="warn"><b>Swing trades are held overnight and over weekends.</b> News, results or global events '
                'can make a stock gap below the stop-loss. Use small size. This tool is for paper trading and learning, '
                'not investment advice.</div>', unsafe_allow_html=True)

    n_ = now_ist()
    mkt_hours = n_.weekday() < 5 and dtime(9, 15) <= n_.time() <= dtime(15, 30)
    if mkt_hours:
        st.markdown('<div class="note">The market is open now, so <b>today\'s candle is not final</b>. This tab is meant to be '
                    'checked after 3:30 PM IST, when the day\'s candle is complete.</div>', unsafe_allow_html=True)

    rc = st.columns([1, 3])
    if rc[0].button("Refresh Swing data", key="sw_refresh"):
        st.cache_data.clear()
        st.rerun()

    with st.spinner("Getting daily prices for the Swing scan (cached for a few hours)..."):
        try:
            sdata = fetch_swing_daily(tuple(symbols))
        except Exception as e:
            sdata = {}
            st.error(f"Could not get daily prices: {e}")
        snifty = fetch_swing_nifty()
    if not sdata:
        st.warning("No daily data came back from Yahoo Finance. Press Refresh Swing data in a minute.")
        return

    # Market trend (10): Nifty 50 above its 50-day average
    ctx = {"nifty_above50": False, "nifty_txt": "Nifty 50 data is not available right now, so market points are 0."}
    try:
        if snifty is not None and len(snifty) >= 55:
            nc = snifty.Close.to_numpy(float)
            sma50n = float(np.mean(nc[-50:]))
            ctx["nifty_above50"] = bool(nc[-1] > sma50n)
            ctx["nifty_txt"] = (f"Nifty 50 {nc[-1]:,.0f} is {'above' if ctx['nifty_above50'] else 'below'} its 50-day "
                                f"average ({sma50n:,.0f})")
    except Exception:
        pass
    if not ctx["nifty_above50"]:
        st.markdown('<div class="warn"><b>Market trend is weak, swing trades are riskier now.</b> '
                    f'{_html.escape(ctx["nifty_txt"])}</div>', unsafe_allow_html=True)
    else:
        st.caption(ctx["nifty_txt"])

    latest = max(d.index[-1] for d in sdata.values())
    P3 = dict(pmin=(ps_min if ps_on else pmin), pmax=(ps_max if ps_on else pmax), min_vol=min_vol,
              risk=swing_risk, capital=capital, lev=lev)
    rows, skipped = [], []
    for sym, d in sdata.items():
        try:
            if d.index[-1].date() != latest.date():   # stale or halted stock
                skipped.append(sym)
                continue
            r = swing_score(sym, d, P3, ctx)
            if r:
                rows.append(r)
            else:
                skipped.append(sym)
        except Exception:
            skipped.append(sym)                       # a bad stock is skipped, the scan continues
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["ticks", "Score"], ascending=[False, False]).reset_index(drop=True)
    else:
        df = pd.DataFrame()

    good = df[(df.ticks >= 3) & (df.Score >= swing_min)].head(10) if len(df) else pd.DataFrame()
    k = st.columns(4)
    for col, val, lab in zip(k, [len(sdata), len(df), len(good), now_ist().strftime("%H:%M:%S")],
                             ["Stocks scanned", "Passed basic filter", f"Score {swing_min}+ and 3+ ticks",
                              "Last updated (IST)"]):
        col.markdown(f'<div class="kpi"><b>{val}</b><span>{lab.upper()}</span></div>', unsafe_allow_html=True)
    if ps_on:
        n_rng = sum(1 for d_ in sdata.values() if len(d_) and ps_min <= float(d_["Close"].iloc[-1]) <= ps_max)
        st.markdown(f"**Price screen ON: Rs {ps_min:,.0f} to Rs {ps_max:,.0f}, {n_rng} stocks in range**")
    st.caption(f"Latest daily candle: {latest.strftime('%d %b %Y')} · daily data is cached for 4 hours, so press "
               f"Refresh Swing data after the close for the final candle.")

    t1, t2 = st.tabs(["📈 Top 10 Swing", "📒 Swing paper trades"])

    # -------------------------------------------------------- top 10 swing cards
    with t1:
        if not len(df):
            st.info("No stock passed the basic filter. Try lowering the volume filter in the sidebar, or untick the price screen.")
        elif not len(good):
            st.markdown('<div class="warn"><b>No good swing setup today. Waiting is also a trade.</b><br>'
                        'No stock has 3 or more ticks and your minimum score right now.</div>', unsafe_allow_html=True)
        else:
            try:
                top3 = [SECTOR_OF.get(s) for s in list(good.Symbol)[:3]]
                top3 = [x for x in top3 if x]
                if len(top3) >= 2 and pd.Series(top3).value_counts().max() >= 2:
                    st.markdown('<div class="warn"><b>Top picks are concentrated in one sector.</b> '
                                'If that sector turns, most of the list turns with it.</div>', unsafe_allow_html=True)
            except Exception:
                pass
            why = why_map(good, sdata, "daily")
            cols = st.columns(3)
            for idx, (_, r) in enumerate(good.iterrows()):
                res = result_soon(r["Symbol"], latest.strftime("%Y-%m-%d"), 7)
                if res.get("within"):
                    res_html = (f'<div class="warn">Results on {_html.escape(res["date"])}, within 7 days. '
                                f'Results can gap the stock past your stop.</div>')
                elif res.get("known"):
                    res_html = f'<div class="sub">Next results: {_html.escape(res["date"])} (not within 7 days)</div>'
                else:
                    res_html = '<div class="sub">Check the results date on NSE before buying.</div>'
                tagh = "".join(f'<span class="pill label" style="margin:2px 4px 2px 0">{_html.escape(tg)}</span>'
                               for tg in r["tags"]) or '<span class="sub">No setup tags yet</span>'
                checklist = "".join(f'<div class="sub">{"✅" if ok else "❌"} {_html.escape(nm)}</div>'
                                    for nm, ok in r["checks"])
                chips = "".join(f"<span>{nm} {v:.0f}/{mx}</span>" for nm, v, mx in
                                [("Uptrend", r["Up"], 25), ("Pullback", r["Pull"], 25), ("Turn up", r["Turn"], 25),
                                 ("Not extended", r["Risk"], 15), ("Market", r["Market"], 10)])
                wide = '<div class="warn">Wide stop, reduce size</div>' if bool(r["Wide"]) else ""
                t2_txt = r.get("T2Txt") or "the previous swing high is not available"
                gap_txt = '<div class="sub">Gap down of more than 2% in the last 5 sessions: no points in this part.</div>' if bool(r["Gap"]) else ""
                html = "".join([
                    f'<div class="pick long"><h3>#{idx + 1} {r["Symbol"]}<span class="pill score">{r["Score"]:.0f}/100</span></h3>',
                    f'<div class="bar"><i style="width:{min(float(r["Score"]), 100):.0f}%"></i></div>',
                    f'<div class="sub"><span class="pill label" style="margin-left:0">{_html.escape(r["Label"])}</span></div>',
                    f'<div class="grid"><div>Close<b>{r["Close"]:.2f}</b></div><div>Change<b>{r["Chg %"]:+.2f}%</b></div>'
                    f'<div>Volume<b>{r["VolX"]:.1f}x</b></div>',
                    f'<div>Entry<b>{r["Entry"]:.2f}</b></div><div>Stop<b>{r["Stop"]:.2f}</b></div>'
                    f'<div>Target 1<b>{r["T1"]:.2f}</b></div></div>',
                    f'<div class="sub">{_html.escape(t2_txt)}</div>',
                    f'<div class="sub">Support it is near: <b>{_html.escape(r["Support"])}</b></div>',
                    (f'<div class="sub">{_html.escape(r["Overhead"])}</div>' if r.get("Overhead") else ""),
                    f'<div class="sub">Pullback {r["PullPct"]:+.1f}% from the swing high over {int(r["PullDays"])} session(s) · '
                    f'{r["FromHigh"]:.1f}% below the 52-week high · RSI {r["RSI"]:.0f}</div>',
                    f'<div class="sub">Shares for Rs {swing_risk:,} risk: <b>{int(r["Qty"])}</b> '
                    f'(risk Rs {r["Risk/sh"]:.2f} per share, {r["RiskPct"]:.1f}% of entry)</div>',
                    wide,
                    f'<div class="sub">Prev close: {r["PrevClose"]:.2f} ({_html.escape(r["PrevDate"])})</div>',
                    f'<div>{tagh}</div>',
                    f'<div class="sub"><b>Checks: {int(r["ticks"])} of 5</b></div>',
                    checklist,
                    f'<div class="sub">Turn-up: {_html.escape(r["TurnTxt"])} · pullback volume {r["VolRatio"]:.2f}x the 20-day average</div>',
                    gap_txt,
                    res_html,
                    f'<div class="sub"><b>Plan:</b> review in 3 to 10 trading days. Exit if the stop is hit on a closing basis, '
                    f'or if the price closes below the 20-day average two days in a row.</div>',
                    f'<div class="chips">{chips}</div>', why.get(r["Symbol"], ""), '</div>'])
                with cols[idx % 3]:
                    st.markdown(html, unsafe_allow_html=True)
                    if st.button("Paper trade this swing", key=f"sw_{r['Symbol']}_{idx}"):
                        j = st.session_state.swing_journal
                        if len(j[(j.symbol == r["Symbol"]) & (j.status == "OPEN")]):
                            st.warning("Already open.")
                        elif int(r["Qty"]) < 1:
                            st.warning("Quantity is 0 with your risk and capital settings.")
                        else:
                            swing_add(r.to_dict())
                            st.success("Saved as a Swing paper trade. See the Swing paper trades tab.")
            st.caption("Score is for ranking only. It is not a chance of winning. A gap down can jump straight past your stop.")
            why_notes()
            with st.expander("All scores"):
                show = ["Symbol", "Score", "ticks", "Label", "Close", "Chg %", "VolX", "PullPct", "PullDays", "FromHigh",
                        "RSI", "Support", "Up", "Pull", "Turn", "Risk", "Market"]
                st.dataframe(df[show].rename(columns={"ticks": "Ticks of 5"}), hide_index=True, width="stretch")
                if skipped:
                    st.write(f"Skipped (filter, stale data or missing Yahoo data): {', '.join(skipped)}")

    # -------------------------------------------------------- swing paper trades and journal
    with t2:
        j = st.session_state.swing_journal
        op = j[j.status == "OPEN"]
        st.markdown(f"##### Open swing trades ({len(op)})")
        if len(op):
            lastpx = {s: float(d.Close.iloc[-1]) for s, d in sdata.items()}
            o = op[["id", "date", "symbol", "entry", "stop", "target", "qty", "score", "label"]].copy()
            o["Last close"] = o.symbol.map(lastpx)
            o["Open P&L"] = ((o["Last close"] - o.entry) * o.qty).round(0)
            o["Days held"] = [_days_held(x) for x in o.date]
            st.dataframe(o, hide_index=True, width="stretch")
            st.markdown("**Enter the exit price and exit date when you close it**")
            a, b, c_ = st.columns(3)
            cid = a.selectbox("Close trade #", list(op.id.astype(int)), key="sw_cid")
            sym_ = op[op.id == cid].symbol.iloc[0]
            px = b.number_input("Exit price", 0.0, 1000000.0, float(lastpx.get(sym_, 0.0)), 0.05, key="sw_px")
            xd = c_.date_input("Exit date", value=now_ist().date(), key="sw_xd")
            if st.button("Save swing exit", key="sw_exit"):
                if px <= 0:
                    st.warning("Enter the exit price first.")
                elif pd.Timestamp(xd).date() < pd.Timestamp(op[op.id == cid].date.iloc[0]).date():
                    st.warning("The exit date is before the entry date.")
                else:
                    swing_close(j.index[j.id == cid][0], float(px), str(pd.Timestamp(xd).date()))
                    st.rerun()
        else:
            st.caption("No open swing trades.")

        cl = j[j.status == "CLOSED"].copy()
        st.markdown(f"##### Closed swing trades ({len(cl)})")
        if len(cl):
            for c_ in ("net", "gross", "costs", "r", "days"):
                cl[c_] = pd.to_numeric(cl[c_], errors="coerce")
            m = st.columns(5)
            m[0].metric("Trades", len(cl))
            m[1].metric("Win rate", f"{(cl.net > 0).mean() * 100:.0f}%")
            m[2].metric("Net P&L (Rs)", f"{cl.net.sum():,.0f}")
            m[3].metric("Average win (Rs)", f"{cl.net[cl.net > 0].mean():,.0f}" if (cl.net > 0).any() else "-")
            m[4].metric("Average loss (Rs)", f"{cl.net[cl.net <= 0].mean():,.0f}" if (cl.net <= 0).any() else "-")
            st.dataframe(cl.sort_values("id", ascending=False), hide_index=True, width="stretch")
        else:
            st.caption("No closed swing trades yet. Save an exit price above to close one.")

        # ---- All four setups side by side (each journal is kept separate, nothing is merged)
        st.markdown("##### All four setups compared")
        ij = st.session_state.get("journal")
        bj = st.session_state.get("btst_journal")
        rows_cmp = []
        if ij is not None and len(ij):
            ii = ij[ij.status != "OPEN"].copy()
            ii["net"] = pd.to_numeric(ii["net"], errors="coerce")
            rows_cmp.append(_setup_stats("Intraday", ii.net[ii.setup != "Early Bounce"]))
            rows_cmp.append(_setup_stats("Early Bounce", ii.net[ii.setup == "Early Bounce"]))
        if bj is not None and len(bj):
            bb = bj[bj.status == "CLOSED"].copy()
            bb["net"] = pd.to_numeric(bb["net"], errors="coerce")
            rows_cmp.append(_setup_stats("BTST", bb.net))
        cc = cl["net"] if len(cl) else pd.Series(dtype=float)
        rows_cmp.append(_setup_stats("Swing", cc))
        cmp_df = pd.DataFrame(rows_cmp)
        st.dataframe(cmp_df, hide_index=True, width="stretch")
        st.caption("Average win is the mean profit of the winning trades, average loss the mean loss of the losing ones. "
                   "The ratio is average win divided by average loss, so 2.0 means a win pays twice what a loss costs.")

        st.markdown("##### Keep your swing journal safe")
        d1, d2 = st.columns(2)
        d1.download_button("Download swing journal (CSV)", st.session_state.swing_journal.to_csv(index=False),
                           "swing_journal.csv", "text/csv", key="sw_dl")
        up = d2.file_uploader("Upload swing journal (CSV)", type="csv", key="sw_up")
        if up is not None and st.button("Load this swing file", key="sw_load"):
            st.session_state.swing_journal = swing_norm(pd.read_csv(up))
            swing_save()
            st.rerun()
        st.caption("Streamlit Cloud can reset saved files when the app restarts. Download the swing journal after each trade.")


def _days_held(start):
    """Trading days held so far (weekdays only). Never raises."""
    try:
        return int(np.busday_count(pd.Timestamp(start).date(), now_ist().date()))
    except Exception:
        return 0


def _setup_stats(name, nets):
    """One row of the four-setup comparison. Missing numbers are shown as a dash, never as 'None'."""
    s = pd.to_numeric(pd.Series(nets), errors="coerce").dropna()
    wins = s[s > 0]
    losses = s[s <= 0]
    avg_w = float(wins.mean()) if len(wins) else np.nan
    avg_l = float(losses.mean()) if len(losses) else np.nan
    ratio = (avg_w / abs(avg_l)) if (len(wins) and len(losses) and avg_l != 0) else np.nan
    return {"Setup": name, "Trades": int(len(s)),
            "Wins": int(len(wins)),
            "Win rate %": (round(len(wins) / len(s) * 100) if len(s) else 0),
            "Average win (Rs)": (round(avg_w) if avg_w == avg_w else "-"),
            "Average loss (Rs)": (round(avg_l) if avg_l == avg_l else "-"),
            "Win / loss ratio": (round(ratio, 2) if ratio == ratio else "-"),
            "Net P&L (Rs)": (round(float(s.sum())) if len(s) else 0)}


def swing_safe():
    """Safety wrapper: a Swing failure shows a message and never breaks the other tabs."""
    if "swing_journal" not in st.session_state:
        st.session_state.swing_journal = swing_load()
    try:
        swing_body()
    except Exception as e:
        st.error(f"The Swing scan failed: {type(e).__name__}: {e}. Press Refresh Swing data in a minute. "
                 f"The other tabs are not affected.")


# Four main tabs. Intraday re-runs by itself during market hours; BTST, Early Bounce and Swing refresh by button.
# Two main tabs. Intraday re-runs by itself during market hours; BTST refreshes with its button.
# Auto refresh: during market hours the intraday body re-runs by itself every 1 or 2 minutes.
_run_every = ("60s" if every.startswith("1") else "120s") if (auto and market_open()) else None
# ============================================================ POSITIONAL (weeks to months)
# Added 2026-12-26. Everything in this section is new and sits on its own. Nothing above it is changed,
# so the Intraday, BTST, Early Bounce and Swing tabs keep working exactly as they did.
# Long uptrends, a breakout or a pullback to the 50-day average, checked once or twice a week after 3:30 PM IST.
POSITIONAL_JOURNAL = "positional_journal.csv"
POSITIONAL_COLS = ["id", "date", "symbol", "entry", "stop", "qty", "score", "status", "exit", "exit_date",
                   "gross", "costs", "net", "r", "days", "label", "note"]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_positional_daily(symbols):
    """Daily candles for the Positional tab, cached for 6 hours (it is checked once or twice a week).
    Two years are downloaded so the 200-day average and its slope are real and the 52-week high is a real
    one. A bad batch or a bad symbol is skipped, never a crash."""
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tick = [s + ".NS" for s in part]
        try:
            raw = yf.download(tick, period="2y", interval="1d", group_by="ticker",
                              auto_adjust=False, progress=False, threads=True)
        except Exception:
            continue
        for s, t in zip(part, tick):
            try:
                d = clean(raw, t, len(tick) > 1)
                if d is None:
                    continue
                d = d.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                d["Volume"] = d["Volume"].fillna(0)
                if len(d) > 235:            # enough history for a 200-day average 20 sessions ago
                    out[s] = d
            except Exception:
                continue
    return out


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_positional_weekly(symbols):
    """Weekly candles for the weekly confirmation points, cached for 6 hours."""
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tick = [s + ".NS" for s in part]
        try:
            raw = yf.download(tick, period="2y", interval="1wk", group_by="ticker",
                              auto_adjust=False, progress=False, threads=True)
        except Exception:
            continue
        for s, t in zip(part, tick):
            try:
                d = clean(raw, t, len(tick) > 1)
                if d is None:
                    continue
                d = d.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                if len(d) >= 16:
                    out[s] = d
            except Exception:
                continue
    return out


def _pos_ret(c, days):
    """Return over the last `days` sessions in percent, or None when there is not enough history."""
    try:
        if len(c) > days:
            base = float(c[-1 - days])
            if base > 0:
                return (float(c[-1]) / base - 1) * 100
    except Exception:
        pass
    return None


def _pos_pct(x):
    """A percent for a card. Never prints 'None'."""
    try:
        if x is None or x != x:
            return "n/a"
        return f"{float(x):+.1f}%"
    except Exception:
        return "n/a"


def _pos_num(x, dp=2):
    """A number for a card. Never prints 'None'."""
    try:
        if x is None or x != x:
            return "n/a"
        return f"{float(x):,.{dp}f}"
    except Exception:
        return "n/a"


# ---- Positional journal (its own file, separate from the other three journals)
def positional_norm(df):
    for c_ in POSITIONAL_COLS:
        if c_ not in df.columns:
            df[c_] = np.nan
    df = df[POSITIONAL_COLS].copy()
    for c_ in ("date", "symbol", "status", "exit_date", "label", "note"):
        df[c_] = df[c_].fillna("").astype(str)
    for c_ in ("id", "entry", "stop", "qty", "score", "exit", "gross", "costs", "net", "r", "days"):
        df[c_] = pd.to_numeric(df[c_], errors="coerce")
    return df


def positional_load():
    if os.path.exists(POSITIONAL_JOURNAL):
        try:
            return positional_norm(pd.read_csv(POSITIONAL_JOURNAL))
        except Exception:
            pass
    return positional_norm(pd.DataFrame(columns=POSITIONAL_COLS))


def positional_save():
    try:
        st.session_state.positional_journal.to_csv(POSITIONAL_JOURNAL, index=False)
    except Exception:
        pass


def positional_add(r):
    j = st.session_state.positional_journal
    nid = int(pd.to_numeric(j["id"], errors="coerce").max() + 1) if len(j) else 1
    new = {"id": nid, "date": r["_date"], "symbol": r["Symbol"], "entry": r["Entry"], "stop": r["Stop"],
           "qty": r["Qty"], "score": r["Score"], "status": "OPEN", "label": "Positional"}
    st.session_state.positional_journal = positional_norm(pd.concat([j, pd.DataFrame([new])], ignore_index=True))
    positional_save()


def positional_close(i, price, exit_date):
    """Close a positional trade with the exit price and exit date the owner types in."""
    j = st.session_state.positional_journal
    r = j.loc[i]
    q = float(r.qty) if pd.notna(r.qty) else 0.0
    gross = (price - float(r.entry)) * q
    costs = 2 * cfg["flat"] + cfg["pct"] / 100 * (float(r.entry) + price) * q
    risk = (float(r.entry) - float(r.stop)) * q
    held = 0
    try:
        held = int(np.busday_count(pd.Timestamp(r.date).date(), pd.Timestamp(exit_date).date()))
    except Exception:
        held = 0
    j.loc[i, ["status", "exit", "exit_date"]] = ["CLOSED", round(price, 2), str(exit_date)]
    j.loc[i, ["gross", "costs", "net"]] = [round(gross, 2), round(costs, 2), round(gross - costs, 2)]
    j.loc[i, "r"] = round((gross - costs) / risk, 2) if risk > 0 else np.nan
    j.loc[i, "days"] = held
    st.session_state.positional_journal = j
    positional_save()


def positional_score(sym, d, w, P, ctx):
    """Score one stock 0-100 for the Positional setup.
    Daily candles carry the trend, the setup and the risk; the weekly candles confirm it.
    ctx holds the Nifty returns and the top-20% cut-offs for relative strength.
    Returns a dict (same column names as the other tabs, so the shared news box and the journal work),
    or None when the stock fails the price / liquidity filter or has too little data."""
    d = d.copy()
    if len(d) < 235:
        return None
    o, h, l, c, v = (d[x].to_numpy(float) for x in ("Open", "High", "Low", "Close", "Volume"))
    close = float(c[-1])
    if close <= 0:
        return None
    avg20v = float(np.mean(v[-21:-1]))
    if not (P["pmin"] <= close <= P["pmax"]) or avg20v < P["min_vol"]:
        return None

    sma50_s = pd.Series(c).rolling(50).mean().to_numpy()
    sma200_s = pd.Series(c).rolling(200).mean().to_numpy()
    sma20 = float(np.mean(c[-20:]))
    sma50 = float(sma50_s[-1])
    sma200 = float(sma200_s[-1])
    sma200_prev = float(sma200_s[-21])       # the 200-day average a month ago
    n = len(c)
    tags = []

    # ---------------- A. Long-term trend (30)
    above50 = bool(close > sma50)
    above200 = bool(close > sma200)
    stacked = bool(sma50 > sma200)
    slope_up = bool(sma200 > sma200_prev)
    A = (7.0 if above50 else 0.0) + (8.0 if above200 else 0.0) + (7.0 if stacked else 0.0) + (8.0 if slope_up else 0.0)
    trend_ok = above50 and above200 and stacked and slope_up
    if trend_ok:
        tags.append("Long-term uptrend")

    # ---------------- B. Relative strength (25)
    r3 = _pos_ret(c, 63)        # about 3 months of sessions
    r6 = _pos_ret(c, 126)       # about 6 months
    n3, n6 = ctx.get("nifty3"), ctx.get("nifty6")
    beat3 = bool(r3 is not None and n3 is not None and r3 > n3)
    beat6 = bool(r6 is not None and n6 is not None and r6 > n6)
    top3 = bool(r3 is not None and ctx.get("p80_3") is not None and r3 >= ctx["p80_3"])
    top6 = bool(r6 is not None and ctx.get("p80_6") is not None and r6 >= ctx["p80_6"])
    B = (6.0 if beat3 else 0.0) + (6.0 if beat6 else 0.0) + (7.0 if top3 else 0.0) + (6.0 if top6 else 0.0)
    if beat3 and beat6:
        tags.append("Beating Nifty")
    if top3 or top6:
        tags.append("Top 20% strength")

    # ---------------- C. Setup (25)
    def _base(win):
        if n < win + 2:
            return None, None
        seg_h = h[n - win - 1:n - 1]
        seg_l = l[n - win - 1:n - 1]
        if len(seg_h) < win * 0.9:
            return None, None
        return float(np.max(seg_h)), float(np.min(seg_l))

    hi60, lo60 = _base(60)                 # about 3 months
    hi90, lo90 = _base(90)                 # about 4.5 months
    range60 = (hi60 - lo60) / hi60 * 100 if hi60 else 99.0
    range90 = (hi90 - lo90) / hi90 * 100 if hi90 else 99.0
    bo60 = bool(hi60 and close > hi60 and range60 <= 35.0)
    bo90 = bool(hi90 and close > hi90 and range90 <= 40.0)
    high52 = float(np.max(h[-251:-1])) if n >= 251 else float(np.max(h[:-1]))
    new_high = bool(close >= high52)
    volx = float(v[-1]) / avg20v if avg20v > 0 else 0.0
    vol_ok = bool(volx >= 1.5)

    dist50 = (close - sma50) / sma50 * 100 if sma50 > 0 else 99.0
    uptrend = above200 and stacked
    rng = float(h[-1] - l[-1])
    body = float(c[-1] - o[-1])
    turn_up = bool(body > 0 and (close > float(h[-2]) or
                                 (close > float(c[-2]) and rng > 0 and body / rng >= 0.5)))
    pull_setup = bool(uptrend and -1.0 <= dist50 <= 4.0)
    if (bo60 or bo90 or new_high) and vol_ok:
        C, setup_txt = 25.0, ("New 52-week high" if new_high else
                              ("Breakout from a 3-month base" if bo60 else "Breakout from a 4-month base"))
        tags.append("Breakout on volume")
    elif bo60 or bo90 or new_high:
        C, setup_txt = 15.0, ("New 52-week high, volume still light" if new_high else
                              "Breakout, volume still light")
    elif pull_setup and turn_up:
        C, setup_txt = 25.0, "Pullback to the 50-day average, turning up"
        tags.append("50-day pullback")
    elif pull_setup:
        C, setup_txt = 12.0, "At the 50-day average, no turn-up candle yet"
    else:
        C, setup_txt = 0.0, "No breakout and no pullback to the 50-day average"

    # ---------------- D. Weekly confirmation (10)
    above10w = wtrend_up = False
    wclose = w10 = None
    if w is not None and len(w) >= 16:
        try:
            wc = w["Close"].to_numpy(float)
            w10 = float(np.mean(wc[-10:]))
            w10_prev = float(np.mean(wc[-14:-4]))
            wclose = float(wc[-1])
            above10w = bool(wclose > w10)
            wtrend_up = bool(w10 > w10_prev)
        except Exception:
            pass
    D = (5.0 if above10w else 0.0) + (5.0 if wtrend_up else 0.0)
    if above10w and wtrend_up:
        tags.append("Weekly trend up")

    # ---------------- Trade plan (built before E, because the stop distance is part of the score)
    brk_level = max([x for x in (hi60, hi90) if x]) if (bo60 or bo90) else None
    if new_high:
        brk_level = high52
    entry = (max(float(h[-1]), brk_level) if brk_level else float(h[-1])) * 1.001
    piv = _pivot_lows(l, 3)
    swing_low = float(l[piv[-1]]) if piv else float(np.min(l[-20:]))
    below = [x for x in (sma50 * 0.999, swing_low * 0.999) if x < entry]
    stop = max(below) if below else entry * 0.95
    risk = entry - stop
    risk_pct = risk / entry * 100 if entry > 0 else 99.0
    qty = int(max(0, min(P["risk"] // risk if risk > 0 else 0, P["capital"] * P["lev"] // entry)))
    trail_at = entry * 1.10                        # once it is up 10%, the stop moves to the 20-day average

    # ---------------- E. Not risky (10)
    gap = False
    for i in range(max(1, n - 10), n):
        s50 = sma50_s[i]
        if s50 != s50:                             # NaN while the 50-day average is still filling
            continue
        if float(o[i]) < float(c[i - 1]) * 0.99 and float(c[i]) < float(s50):
            gap = True
    E = (5.0 if not gap else 0.0) + (5.0 if risk_pct <= 12.0 else 0.0)

    total = float(min(A + B + C + D + E, 100.0))

    # The 5 ticks on each card. "X of 5" is counted from this same list, so it always matches.
    checks = [("Above the 50 and 200-day averages, 50 over 200, 200-day rising", bool(trend_ok)),
              ("Beating Nifty over 3 months and 6 months", bool(beat3 and beat6)),
              ("Breakout on 1.5x volume, or a 50-day pullback turning up", bool(C >= 25.0)),
              ("Weekly above the 10-week average, weekly trend up", bool(above10w and wtrend_up)),
              ("No gap below the 50-day, stop within 12%", bool((not gap) and risk_pct <= 12.0))]
    ticks = sum(1 for _, ok in checks if ok)

    if ticks >= 4 and C >= 25.0:
        label = "Positional setup"
    elif trend_ok:
        label = "Uptrend, waiting for a setup"
    elif above200:
        label = "Above the 200-day, trend not confirmed"
    else:
        label = "Not in an uptrend"

    return {"Symbol": sym, "Side": "LONG", "Close": round(close, 2),
            "Chg %": round((close / float(c[-2]) - 1) * 100, 2) if float(c[-2]) > 0 else 0.0,
            "VolX": round(volx, 2),
            "Score": round(total, 1), "Label": label, "Setup": setup_txt, "tags": tags,
            "checks": checks, "ticks": ticks,
            "Trend": round(A, 1), "Strength": round(B, 1), "Set": round(C, 1), "Weekly": round(D, 1), "Risk": round(E, 1),
            "Ret3": r3, "Ret6": r6, "Nifty3": n3, "Nifty6": n6, "Beat3": beat3, "Beat6": beat6,
            "Entry": round(entry, 2), "Stop": round(stop, 2), "Risk/sh": round(risk, 2),
            "RiskPct": round(risk_pct, 2), "Qty": qty, "Wide": bool(risk_pct > 12.0),
            "TrailAt": round(trail_at, 2), "BrkLevel": (round(brk_level, 2) if brk_level else np.nan),
            "Sma20": round(sma20, 2), "Sma50": round(sma50, 2), "Sma200": round(sma200, 2),
            "SwingLow": round(swing_low, 2), "High52": round(high52, 2), "FromHigh": round((high52 - close) / high52 * 100, 1) if high52 > 0 else 0.0,
            "WClose": wclose, "W10": w10, "Gap": gap, "Dist50": round(dist50, 2),
            "PrevClose": round(float(c[-2]), 2), "PrevDate": d.index[-2].strftime("%a %d %b"),
            "_date": d.index[-1].strftime("%Y-%m-%d")}


def positional_body():
    """The whole Positional tab. Wrapped by positional_safe() so a failure here can never break the other tabs."""
    st.markdown('<div class="note">Positional looks for stocks in a <b>long uptrend</b> that are <b>breaking out of a base</b> '
                'or <b>pulling back to the 50-day average</b>. Hold for weeks or months and trail the stop. Best checked '
                'once or twice a week after 3:30 PM IST.</div>', unsafe_allow_html=True)
    with st.expander("ℹ️ How the Positional score works", expanded=False):
        st.markdown("""
Every stock gets up to **100 points** from daily candles, with the weekly chart as a confirmation:
- **Long-term trend (30):** price above the 50-day average (7) and the 200-day average (8), the 50-day above the 200-day (7), and the 200-day average rising over the last month (8).
- **Relative strength (25):** its 3-month return (6) and 6-month return (6) both better than Nifty 50, plus 7 points when its 3-month return is in the top 20% of the stocks scanned and 6 points when its 6-month return is.
- **Setup (25):** either a breakout above a 3-month or longer base or a new 52-week high **on at least 1.5x the 20-day average volume** (25, or 15 while the volume is still light), or a pullback to the 50-day average inside an uptrend **with a turn-up candle** (25, or 12 before the turn-up).
- **Weekly confirmation (10):** the weekly close is above the 10-week average (5) and the 10-week average is rising (5).
- **Not risky (10):** no gap-down below the 50-day average in the last 10 sessions (5), and the stop is no more than 12% below the entry (5).

A card is only shown when it has **at least 4 of the 5 ticks** and reaches your minimum score. If nothing qualifies you get "No positional setup this week. Waiting is also a trade."

**Trade plan:** entry just above the breakout level or the latest high. Initial stop below the 50-day average or the last major swing low, whichever is nearer. **No fixed target:** once the stock is 10% up, move the stop up to the 20-day average and keep moving it as that average rises.
""")
    st.markdown('<div class="warn"><b>Positional trades are held for weeks.</b> News, results and global events can cause gaps '
                'below the stop. Paper trading and learning only, not investment advice.</div>', unsafe_allow_html=True)

    n_ = now_ist()
    if n_.weekday() < 5 and dtime(9, 15) <= n_.time() <= dtime(15, 30):
        st.markdown('<div class="note">The market is open now, so <b>today\'s candle is not final</b>. This tab is meant to be '
                    'checked after 3:30 PM IST, once or twice a week.</div>', unsafe_allow_html=True)

    rc = st.columns([1, 3])
    if rc[0].button("Refresh positional data", key="pos_refresh"):
        st.cache_data.clear()
        st.rerun()

    with st.spinner("Getting daily and weekly prices for the positional scan (cached for 6 hours)..."):
        try:
            pdata = fetch_positional_daily(tuple(symbols))
        except Exception as e:
            pdata = {}
            st.error(f"Could not get daily prices: {e}")
        try:
            pweek = fetch_positional_weekly(tuple(symbols))
        except Exception:
            pweek = {}
        snifty = fetch_swing_nifty()
    if not pdata:
        st.warning("No daily data came back from Yahoo Finance. Press Refresh positional data in a minute.")
        return

    # Nifty 50 returns over the same windows, so relative strength is measured against the index
    ctx = {"nifty3": None, "nifty6": None, "p80_3": None, "p80_6": None, "nifty_txt": "Nifty 50 data is not available right now, so relative strength is only compared with the cut-offs below."}
    try:
        if snifty is not None and len(snifty) > 130:
            nc = snifty.Close.to_numpy(float)
            ctx["nifty3"] = _pos_ret(nc, 63)
            ctx["nifty6"] = _pos_ret(nc, 126)
            if ctx["nifty3"] is not None and ctx["nifty6"] is not None:
                ctx["nifty_txt"] = (f"Nifty 50: {_pos_pct(ctx['nifty3'])} over 3 months, "
                                    f"{_pos_pct(ctx['nifty6'])} over 6 months")
    except Exception:
        pass

    # The top-20% cut-offs for relative strength, from the same stocks this scan looks at
    try:
        r3s, r6s = [], []
        for sym, d in pdata.items():
            cc = d["Close"].to_numpy(float)
            a, b = _pos_ret(cc, 63), _pos_ret(cc, 126)
            if a is not None:
                r3s.append(a)
            if b is not None:
                r6s.append(b)
        if len(r3s) >= 10:
            ctx["p80_3"] = float(np.percentile(r3s, 80))
        if len(r6s) >= 10:
            ctx["p80_6"] = float(np.percentile(r6s, 80))
    except Exception:
        pass

    latest = max(d.index[-1] for d in pdata.values())
    P5 = dict(pmin=(ps_min if ps_on else pmin), pmax=(ps_max if ps_on else pmax), min_vol=min_vol,
              risk=pos_risk, capital=capital, lev=lev)
    rows, skipped = [], []
    for sym, d in pdata.items():
        try:
            if d.index[-1].date() != latest.date():     # stale or halted stock
                skipped.append(sym)
                continue
            r = positional_score(sym, d, pweek.get(sym), P5, ctx)
            if r:
                rows.append(r)
            else:
                skipped.append(sym)
        except Exception:
            skipped.append(sym)                          # a bad stock is skipped, the scan continues
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["ticks", "Score"], ascending=[False, False]).reset_index(drop=True)
    else:
        df = pd.DataFrame()

    good = df[(df.ticks >= 4) & (df.Score >= pos_min)].head(10) if len(df) else pd.DataFrame()
    k = st.columns(4)
    for col, val, lab in zip(k, [len(pdata), len(df), len(good), now_ist().strftime("%H:%M:%S")],
                             ["Stocks scanned", "Passed basic filter", f"Score {pos_min}+ and 4+ ticks",
                              "Last updated (IST)"]):
        col.markdown(f'<div class="kpi"><b>{val}</b><span>{lab.upper()}</span></div>', unsafe_allow_html=True)
    if ps_on:
        n_rng = sum(1 for d_ in pdata.values() if len(d_) and ps_min <= float(d_["Close"].iloc[-1]) <= ps_max)
        st.markdown(f"**Price screen ON: Rs {ps_min:,.0f} to Rs {ps_max:,.0f}, {n_rng} stocks in range**")
    st.caption(f"{_html.escape(ctx['nifty_txt'])} · latest daily candle {latest.strftime('%d %b %Y')} · daily and weekly "
               f"data is cached for 6 hours, so press Refresh positional data to see a new week's candle.")

    t1, t2 = st.tabs(["🏔️ Top 10 Positional", "📒 Positional paper trades"])

    # -------------------------------------------------------- top 10 positional cards
    with t1:
        if not len(df):
            st.info("No stock passed the basic filter. Try lowering the volume filter in the sidebar, or untick the price screen.")
        elif not len(good):
            st.markdown('<div class="warn"><b>No positional setup this week. Waiting is also a trade.</b><br>'
                        'No stock has 4 or more ticks and your minimum score right now.</div>', unsafe_allow_html=True)
        else:
            why = why_map(good, pdata, "daily")
            cols = st.columns(3)
            for idx, (_, r) in enumerate(good.iterrows()):
                res = result_soon(r["Symbol"], latest.strftime("%Y-%m-%d"), 14)
                if res.get("within"):
                    res_html = (f'<div class="warn">Results on {_html.escape(res["date"])}, within 14 days. '
                                f'Results can gap the stock past your stop.</div>')
                elif res.get("known"):
                    res_html = f'<div class="sub">Next results: {_html.escape(res["date"])} (not within 14 days)</div>'
                else:
                    res_html = '<div class="sub">Check the results date on NSE before buying.</div>'
                tagh = "".join(f'<span class="pill label" style="margin:2px 4px 2px 0">{_html.escape(tg)}</span>'
                               for tg in r["tags"]) or '<span class="sub">No setup tags yet</span>'
                checklist = "".join(f'<div class="sub">{"✅" if ok else "❌"} {_html.escape(nm)}</div>'
                                    for nm, ok in r["checks"])
                chips = "".join(f"<span>{nm} {v:.0f}/{mx}</span>" for nm, v, mx in
                                [("Trend", r["Trend"], 30), ("Strength", r["Strength"], 25), ("Setup", r["Set"], 25),
                                 ("Weekly", r["Weekly"], 10), ("Not risky", r["Risk"], 10)])
                wide = '<div class="warn">Wide stop, reduce size</div>' if bool(r["Wide"]) else ""
                gap_txt = ('<div class="sub">Gap down below the 50-day average in the last 10 sessions: no points in this part.</div>'
                           if bool(r["Gap"]) else "")
                w_txt = (f"Weekly close {_pos_num(r['WClose'])} against a 10-week average of {_pos_num(r['W10'])}"
                         if pd.notna(r["WClose"]) else "Weekly candles were not available for this stock")
                brk_txt = (f'<div class="sub">Breakout level: <b>{_pos_num(r["BrkLevel"])}</b></div>'
                           if pd.notna(r["BrkLevel"]) else "")
                html = "".join([
                    f'<div class="pick long"><h3>#{idx + 1} {r["Symbol"]}<span class="pill score">{r["Score"]:.0f}/100</span></h3>',
                    f'<div class="bar"><i style="width:{min(float(r["Score"]), 100):.0f}%"></i></div>',
                    f'<div class="sub"><span class="pill label" style="margin-left:0">{_html.escape(r["Label"])}</span></div>',
                    f'<div class="grid"><div>Close<b>{r["Close"]:.2f}</b></div><div>Change<b>{r["Chg %"]:+.2f}%</b></div>'
                    f'<div>Volume<b>{r["VolX"]:.1f}x</b></div>',
                    f'<div>Entry<b>{r["Entry"]:.2f}</b></div><div>Stop<b>{r["Stop"]:.2f}</b></div>'
                    f'<div>Shares<b>{int(r["Qty"])}</b></div></div>',
                    f'<div class="sub">Setup: <b>{_html.escape(r["Setup"])}</b></div>',
                    brk_txt,
                    f'<div class="sub">3-month return <b>{_pos_pct(r["Ret3"])}</b> vs Nifty {_pos_pct(r["Nifty3"])} · '
                    f'6-month return <b>{_pos_pct(r["Ret6"])}</b> vs Nifty {_pos_pct(r["Nifty6"])}</div>',
                    f'<div class="sub">{_html.escape(w_txt)}</div>',
                    f'<div class="sub">50-day average {_pos_num(r["Sma50"])} · 200-day average {_pos_num(r["Sma200"])} · '
                    f'last swing low {_pos_num(r["SwingLow"])} · {r["FromHigh"]:.1f}% below the 52-week high</div>',
                    f'<div class="sub">Shares for Rs {pos_risk:,} risk: <b>{int(r["Qty"])}</b> '
                    f'(risk Rs {r["Risk/sh"]:.2f} per share, {r["RiskPct"]:.1f}% of entry)</div>',
                    wide,
                    f'<div class="sub">Prev close: {r["PrevClose"]:.2f} ({_html.escape(r["PrevDate"])})</div>',
                    f'<div>{tagh}</div>',
                    f'<div class="sub"><b>Checks: {int(r["ticks"])} of 5</b></div>',
                    checklist,
                    gap_txt,
                    res_html,
                    f'<div class="sub"><b>Trailing stop:</b> no fixed target. Once the stock is up 10% '
                    f'(about {_pos_num(r["TrailAt"])}), move the stop up to the 20-day average '
                    f'({_pos_num(r["Sma20"])} now) and keep moving it up as that average rises.</div>',
                    f'<div class="chips">{chips}</div>', why.get(r["Symbol"], ""), '</div>'])
                with cols[idx % 3]:
                    st.markdown(html, unsafe_allow_html=True)
                    if st.button("Paper trade this positional", key=f"ps_{r['Symbol']}_{idx}"):
                        j = st.session_state.positional_journal
                        if len(j[(j.symbol == r["Symbol"]) & (j.status == "OPEN")]):
                            st.warning("Already open.")
                        elif int(r["Qty"]) < 1:
                            st.warning("Quantity is 0 with your risk and capital settings.")
                        else:
                            positional_add(r.to_dict())
                            st.success("Saved as a Positional paper trade. See the Positional paper trades tab.")
            st.caption("Score is for ranking only. It is not a chance of winning. A gap down can jump straight past your stop.")
            why_notes()
            with st.expander("All scores"):
                show = ["Symbol", "Score", "ticks", "Label", "Setup", "Close", "Ret3", "Ret6", "VolX", "Dist50",
                        "FromHigh", "Trend", "Strength", "Set", "Weekly", "Risk"]
                st.dataframe(df[show].rename(columns={"ticks": "Ticks of 5"}), hide_index=True, width="stretch")
                if skipped:
                    st.write(f"Skipped (filter, stale data or missing Yahoo data): {', '.join(skipped)}")

    # -------------------------------------------------------- positional paper trades and journal
    with t2:
        j = st.session_state.positional_journal
        op = j[j.status == "OPEN"]
        st.markdown(f"##### Open positional trades ({len(op)})")
        if len(op):
            lastpx = {s: float(d.Close.iloc[-1]) for s, d in pdata.items()}
            o = op[["id", "date", "symbol", "entry", "stop", "qty", "score", "label"]].copy()
            o["Last close"] = o.symbol.map(lastpx)
            o["Open P&L"] = ((o["Last close"] - o.entry) * o.qty).round(0)
            o["Days held"] = [_days_held(x) for x in o.date]
            st.dataframe(o, hide_index=True, width="stretch")
            st.markdown("**Enter the exit price and exit date when you close it**")
            a, b, c_ = st.columns(3)
            cid = a.selectbox("Close trade #", list(op.id.astype(int)), key="pos_cid")
            sym_ = op[op.id == cid].symbol.iloc[0]
            px = b.number_input("Exit price", 0.0, 1000000.0, float(lastpx.get(sym_, 0.0)), 0.05, key="pos_px")
            xd = c_.date_input("Exit date", value=now_ist().date(), key="pos_xd")
            if st.button("Save positional exit", key="pos_exit"):
                if px <= 0:
                    st.warning("Enter the exit price first.")
                elif pd.Timestamp(xd).date() < pd.Timestamp(op[op.id == cid].date.iloc[0]).date():
                    st.warning("The exit date is before the entry date.")
                else:
                    positional_close(j.index[j.id == cid][0], float(px), str(pd.Timestamp(xd).date()))
                    st.rerun()
        else:
            st.caption("No open positional trades.")

        cl = j[j.status == "CLOSED"].copy()
        st.markdown(f"##### Closed positional trades ({len(cl)})")
        if len(cl):
            for c_ in ("net", "gross", "costs", "r", "days"):
                cl[c_] = pd.to_numeric(cl[c_], errors="coerce")
            m = st.columns(6)
            m[0].metric("Trades", len(cl))
            m[1].metric("Win rate", f"{(cl.net > 0).mean() * 100:.0f}%")
            m[2].metric("Net P&L (Rs)", f"{cl.net.sum():,.0f}")
            m[3].metric("Average win (Rs)", f"{cl.net[cl.net > 0].mean():,.0f}" if (cl.net > 0).any() else "-")
            m[4].metric("Average loss (Rs)", f"{cl.net[cl.net <= 0].mean():,.0f}" if (cl.net <= 0).any() else "-")
            m[5].metric("Average holding days", f"{cl.days.mean():.0f}" if cl.days.notna().any() else "-")
            st.dataframe(cl.sort_values("id", ascending=False), hide_index=True, width="stretch")
        else:
            st.caption("No closed positional trades yet. Save an exit price above to close one.")

        # ---- All five setups side by side (each journal is kept separate, nothing is merged)
        st.markdown("##### All five setups compared")
        ij = st.session_state.get("journal")
        bj = st.session_state.get("btst_journal")
        sj = st.session_state.get("swing_journal")
        rows_cmp = []
        if ij is not None and len(ij):
            ii = ij[ij.status != "OPEN"].copy()
            ii["net"] = pd.to_numeric(ii["net"], errors="coerce")
            rows_cmp.append(_setup_stats("Intraday", ii.net[ii.setup != "Early Bounce"]))
            rows_cmp.append(_setup_stats("Early Bounce", ii.net[ii.setup == "Early Bounce"]))
        if bj is not None and len(bj):
            bb = bj[bj.status == "CLOSED"].copy()
            bb["net"] = pd.to_numeric(bb["net"], errors="coerce")
            rows_cmp.append(_setup_stats("BTST", bb.net))
        if sj is not None and len(sj):
            ss = sj[sj.status == "CLOSED"].copy()
            ss["net"] = pd.to_numeric(ss["net"], errors="coerce")
            rows_cmp.append(_setup_stats("Swing", ss.net))
        rows_cmp.append(_setup_stats("Positional", cl["net"] if len(cl) else pd.Series(dtype=float)))
        cmp_df = pd.DataFrame(rows_cmp)
        st.dataframe(cmp_df, hide_index=True, width="stretch")
        st.caption("Average win is the mean profit of the winning trades, average loss the mean loss of the losing ones. "
                   "The ratio is average win divided by average loss, so 2.0 means a win pays twice what a loss costs. "
                   "Each setup keeps its own journal, so nothing is mixed together.")

        st.markdown("##### Keep your positional journal safe")
        d1, d2 = st.columns(2)
        d1.download_button("Download positional journal (CSV)", st.session_state.positional_journal.to_csv(index=False),
                           "positional_journal.csv", "text/csv", key="pos_dl")
        up = d2.file_uploader("Upload positional journal (CSV)", type="csv", key="pos_up")
        if up is not None and st.button("Load this positional file", key="pos_load"):
            st.session_state.positional_journal = positional_norm(pd.read_csv(up))
            positional_save()
            st.rerun()
        st.caption("Streamlit Cloud can reset saved files when the app restarts. Download the positional journal after each trade.")


def positional_safe():
    """Safety wrapper: a Positional failure shows a message and never breaks the other tabs."""
    if "positional_journal" not in st.session_state:
        st.session_state.positional_journal = positional_load()
    try:
        positional_body()
    except Exception as e:
        st.error(f"The positional scan failed: {type(e).__name__}: {e}. Press Refresh positional data in a minute. "
                 f"The other tabs are not affected.")



# ============================================================ Investing tab (sixth tab, long-term, not a trading signal)
INVEST_LIST = "investing_list.csv"
INVEST_COLS = ["id", "added", "symbol", "name", "price", "score", "reason"]
INVEST_BANNER = ("Yahoo fundamentals for Indian stocks can be incomplete or outdated. "
                 "Check the company on Screener.in or the annual report before investing.")
INVEST_NOTE = ("Investing means holding for years. Prices can stay low for a long time. "
               "Never invest money you may need soon. Learning tool only, not investment advice.")
FIN_SECTOR = ("Financial Services",)      # banks, NBFCs, insurers and AMCs: the debt test is skipped for these
# When Yahoo's quote data is empty it gives no sector either, so the app's own peer groups stand in.
INV_SECTOR_MAP = {"Bank": "Financial Services", "Finance": "Financial Services", "IT": "Technology",
                  "FMCG": "Consumer Defensive", "Auto": "Consumer Cyclical", "Pharma": "Healthcare",
                  "Metal": "Basic Materials", "Energy": "Energy", "Realty": "Real Estate",
                  "Capital goods": "Industrials", "Cement": "Basic Materials", "Telecom": "Communication Services",
                  "Chemicals": "Basic Materials", "Consumer": "Consumer Cyclical", "Infra": "Industrials",
                  "PSU": "Industrials", "Power": "Utilities"}


def _inv_num(x):
    """A number from Yahoo as a float, or None. Never a guess, never a crash."""
    try:
        if x is None:
            return None
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return v
    except Exception:
        return None


def _inv_txt(x, dp=2, suffix="", scale=1.0, plus=False):
    """Text for a card. Never prints None, nan or inf: a missing number reads 'data not available'."""
    v = _inv_num(x)
    if v is None:
        return "data not available"
    v = v * scale
    if plus:
        return f"{v:+,.{dp}f}{suffix}"
    return f"{v:,.{dp}f}{suffix}"


def _stmt_growth(fin, row):
    """Growth per year from the annual statements: the latest year against the oldest of the last
    three to five years. Returns (percent per year, years used), or (None, 0) when Yahoo has no
    usable history. Nothing is estimated."""
    try:
        if fin is None or row not in fin.index:
            return None, 0
        s = pd.to_numeric(fin.loc[row], errors="coerce").dropna()
        if len(s) < 2:
            return None, 0
        s = s.iloc[:5]
        newest, oldest = float(s.iloc[0]), float(s.iloc[-1])
        yrs = len(s) - 1
        if oldest <= 0 or yrs < 1:
            return None, 0
        if newest <= 0:                      # profit turned into a loss: negative, not a guess
            return -100.0, yrs
        return ((newest / oldest) ** (1.0 / yrs) - 1) * 100, yrs
    except Exception:
        return None, 0


def _stmt_latest(fin, rows):
    """The latest reported value of the first of these statement lines that Yahoo has, or None."""
    try:
        if fin is None:
            return None
        for row in rows:
            if row in fin.index:
                v = pd.to_numeric(fin.loc[row], errors="coerce").dropna()
                if len(v):
                    return float(v.iloc[0])
    except Exception:
        pass
    return None


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def fetch_investing_prices(symbols):
    """Five years of daily closes for the Investing tab, cached for 12 hours. Adjusted for splits and
    dividends, so the 5-year return is real. A bad symbol or a bad batch is skipped, never a crash."""
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tick = [s + ".NS" for s in part]
        try:
            raw = yf.download(tick, period="5y", interval="1d", group_by="ticker", auto_adjust=True,
                              progress=False, threads=True)
        except Exception:
            continue
        for s, t in zip(part, tick):
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if t not in set(raw.columns.get_level_values(0)):
                        continue
                    d = raw[t]
                else:
                    d = raw
                c = pd.to_numeric(d["Close"], errors="coerce").dropna()
                if len(c) < 60:
                    continue
                out[s] = c.to_numpy(float)
            except Exception:
                continue
    return out


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def fetch_investing_fundamentals(symbols, prices=()):
    """Yahoo fundamentals for the Investing tab, cached for 12 hours. One worker per stock, so a slow
    or unknown stock cannot hold up the rest. When Yahoo's quote data is blocked or empty (it often is
    on a hosted server) the ratios are worked out from the annual statements and the price instead.
    Whatever is still missing stays None and is shown as 'data not available' - nothing is guessed."""
    pmap = {}
    try:
        for s_, p_ in prices:
            pmap[s_] = float(p_)
    except Exception:
        pmap = {}

    def one(s):
        d = {"symbol": s, "name": NAMES.get(s, s), "sector": None, "pe": None, "pb": None, "roe": None,
             "de": None, "margin": None, "div": None, "fcf": None, "rev_cagr": None, "rev_years": 0,
             "earn_cagr": None, "earn_years": 0, "rev_basis": "revenue"}
        try:
            t = yf.Ticker(s + ".NS")
        except Exception:
            return d
        try:
            info = t.info or {}
        except Exception:
            info = {}
        d["name"] = info.get("longName") or info.get("shortName") or d["name"]
        d["sector"] = (info.get("sector") or INV_SECTOR_MAP.get(SECTOR_OF.get(s, ""),
                                                              SECTOR_OF.get(s) or None))
        d["pe"] = _inv_num(info.get("trailingPE"))
        d["pb"] = _inv_num(info.get("priceToBook"))
        d["roe"] = _inv_num(info.get("returnOnEquity"))
        d["de"] = _inv_num(info.get("debtToEquity"))
        d["margin"] = _inv_num(info.get("profitMargins"))
        d["div"] = _inv_num(info.get("dividendYield"))
        d["fcf"] = _inv_num(info.get("freeCashflow"))
        try:
            fin = t.financials
        except Exception:
            fin = None
        d["rev_cagr"], d["rev_years"] = _stmt_growth(fin, "Total Revenue")
        if d["rev_cagr"] is None:
            # banks do not report a Total Revenue line; net interest income is their top line
            d["rev_cagr"], d["rev_years"] = _stmt_growth(fin, "Net Interest Income")
            if d["rev_cagr"] is not None:
                d["rev_basis"] = "net interest income"
        d["earn_cagr"], d["earn_years"] = _stmt_growth(fin, "Net Income")
        if d["fcf"] is None:
            try:
                cf = t.cashflow
                if cf is not None and "Free Cash Flow" in cf.index:
                    v = pd.to_numeric(cf.loc["Free Cash Flow"], errors="coerce").dropna()
                    if len(v):
                        d["fcf"] = _inv_num(float(v.iloc[0]))
            except Exception:
                pass
        # the ratios below are worked out from the reported statements when Yahoo's quote data is empty
        try:
            bs = t.balance_sheet
        except Exception:
            bs = None
        price = pmap.get(s)
        equity = _stmt_latest(bs, ("Stockholders Equity", "Common Stock Equity",
                                   "Total Equity Gross Minority Interest"))
        debt = _stmt_latest(bs, ("Total Debt",))
        shares = _stmt_latest(bs, ("Ordinary Shares Number", "Share Issued"))
        ni = _stmt_latest(fin, ("Net Income", "Net Income Common Stockholders"))
        rev = _stmt_latest(fin, ("Total Revenue", "Operating Revenue", "Net Interest Income"))
        if d["roe"] is None and ni is not None and equity and equity > 0:
            d["roe"] = ni / equity
        if d["de"] is None and debt is not None and equity and equity > 0:
            d["de"] = debt / equity * 100.0          # same unit as Yahoo's debtToEquity (a percentage)
        if d["margin"] is None and ni is not None and rev and rev > 0:
            d["margin"] = ni / rev
        eps = (ni / shares) if (ni is not None and shares and shares > 0) else None
        bvps = (equity / shares) if (equity and shares and shares > 0) else None
        if price and price > 0:
            if d["pe"] is None and eps and eps > 0:
                d["pe"] = price / eps
            if d["pb"] is None and bvps and bvps > 0:
                d["pb"] = price / bvps
        if d["div"] is None:
            try:
                dv = t.dividends
                if dv is not None and len(dv):
                    idx = dv.index
                    cutoff = (pd.Timestamp.now(tz=idx.tz) if getattr(idx, "tz", None)
                              else pd.Timestamp.now()) - pd.Timedelta(days=365)
                    last = dv[idx >= cutoff]
                    if len(last) and price and price > 0:
                        d["div"] = float(last.sum()) / price * 100.0
            except Exception:
                pass
        d["fin"] = bool(d["sector"] in FIN_SECTOR) or (SECTOR_OF.get(s, "") in ("Bank", "Finance"))
        return d

    out = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(one, s) for s in symbols]
        for f in futs:
            try:
                r = f.result()
                out[r["symbol"]] = r
            except Exception:
                continue
    return out


def invest_score(sym, close, fund, sector_pe):
    """Score one company from 0 to 100 for long-term buying:
    quality 35, growth 25, valuation 20, dividend and stability 10, entry zone 10.
    A number Yahoo does not give scores 0 for that part and is shown as 'data not available' -
    it is never guessed. The debt test is skipped for banks and financials, and only then is the
    quality part scaled back up to 35. Returns None when there is no usable price history."""
    try:
        c = np.asarray(close, float)
        if len(c) < 60:
            return None
        price = float(c[-1])
        if price <= 0:
            return None
        sma200 = float(np.mean(c[-200:])) if len(c) >= 200 else None
        win52 = c[-252:] if len(c) >= 252 else c
        high52 = float(np.max(win52))
        peak5 = float(np.max(c))
        ret5 = (price / float(c[0]) - 1) * 100 if float(c[0]) > 0 else None
        fin = bool(fund.get("fin")) or fund.get("sector") in FIN_SECTOR

        parts = {"Quality": [], "Growth": [], "Valuation": [], "Dividend": [], "Entry": []}

        def put(part, label, ok, pts, shown, note=""):
            parts[part].append({"label": label, "ok": bool(ok), "pts": float(pts) if ok else 0.0,
                                "max": float(pts), "shown": shown, "note": note})

        # ---- A. Quality (35)
        roe = fund.get("roe")
        put("Quality", "Return on equity above 15%", roe is not None and roe * 100 > 15, 12,
            _inv_txt(roe, 1, "%", 100))
        de = fund.get("de")
        if fin:
            put("Quality", "Debt-to-equity test", False, 0, "skipped", "Skipped for banks and financials")
        else:
            put("Quality", "Debt-to-equity below 0.5", de is not None and de / 100 < 0.5, 8,
                _inv_txt(de, 2, "", 0.01))
        mg = fund.get("margin")
        put("Quality", "Profit margin at least 8%", mg is not None and mg * 100 >= 8, 8,
            _inv_txt(mg, 1, "%", 100))
        fcf = fund.get("fcf")
        put("Quality", "Free cash flow positive", fcf is not None and fcf > 0, 7,
            (f"Rs {fcf / 1e7:,.0f} cr" if fcf is not None else "data not available"))

        # ---- B. Growth (25): revenue and profit over the last 3 to 5 years
        rc, ry = fund.get("rev_cagr"), fund.get("rev_years") or 0
        put("Growth", f"Revenue growth positive ({fund.get('rev_basis', 'revenue')})", rc is not None and rc > 0, 13,
            (f"{rc:+.1f}%/yr over {ry}y" if rc is not None and ry else "data not available"))
        ec, ey = fund.get("earn_cagr"), fund.get("earn_years") or 0
        put("Growth", "Profit growth positive", ec is not None and ec > 0, 12,
            (f"{ec:+.1f}%/yr over {ey}y" if ec is not None and ey else "data not available"))

        # ---- C. Valuation (20)
        pe = fund.get("pe")
        put("Valuation", "P/E below 40", pe is not None and 0 < pe < 40, 10, _inv_txt(pe, 1))
        put("Valuation", "P/E not far above the sector's usual range", pe is not None and sector_pe is not None
            and 0 < pe <= 1.25 * sector_pe, 10,
            (_inv_txt(pe, 1) + (f" vs sector median {sector_pe:,.1f}" if sector_pe is not None
                                else " · sector median not available")))

        # ---- D. Dividend and stability (10)
        dv = fund.get("div")
        put("Dividend", "Pays a dividend", dv is not None and dv > 0, 5, _inv_txt(dv, 2, "%"))
        put("Dividend", "Has not fallen more than 50% from its 5-year peak", price >= 0.5 * peak5, 5,
            f"{_inv_txt(price / peak5 - 1, 1, '%', 100, plus=True)} from the peak")

        # ---- E. Entry zone (10)
        put("Entry", "Price within 15% of the 200-day average",
            sma200 is not None and abs(price / sma200 - 1) <= 0.15, 5, _inv_txt(sma200, 2))
        put("Entry", "Not more than 10% below the 52-week high", price >= 0.90 * high52, 5,
            f"{_inv_txt(price / high52 - 1, 1, '%', 100, plus=True)} from the 52-week high")

        # quality is scaled to 35 when the debt test is skipped (banks and financials only)
        q_possible = sum(x["max"] for x in parts["Quality"])
        q_earned = sum(x["pts"] for x in parts["Quality"])
        quality = 35.0 * q_earned / q_possible if q_possible > 0 else 0.0
        growth = sum(x["pts"] for x in parts["Growth"])
        val = sum(x["pts"] for x in parts["Valuation"])
        divd = sum(x["pts"] for x in parts["Dividend"])
        entry = sum(x["pts"] for x in parts["Entry"])
        total = quality + growth + val + divd + entry
        checks = [x for part in ("Quality", "Growth", "Valuation", "Dividend", "Entry") for x in parts[part]]
        shown = [x for x in checks if not (x["max"] == 0 and x["shown"] == "skipped")]
        return {"Symbol": sym, "Name": fund.get("name") or NAMES.get(sym, sym), "Sector": fund.get("sector") or "",
                "Score": round(float(total), 1), "Quality": round(quality, 1), "Growth": round(growth, 1),
                "Valuation": round(val, 1), "Dividend": round(divd, 1), "Entry": round(entry, 1),
                "ticks": sum(1 for x in shown if x["ok"]), "tot": len(shown), "checks": checks,
                "Price": round(price, 2), "PE": _inv_txt(pe, 1), "PB": _inv_txt(fund.get("pb"), 2),
                "ROE": _inv_txt(roe, 1, "%", 100),
                "DE": ("skipped (bank/financial)" if fin else _inv_txt(de, 2, "", 0.01)),
                "Div": _inv_txt(dv, 2, "%"), "Ret5": _inv_txt(ret5, 0, "%", 1, plus=True),
                "SMA200": _inv_txt(sma200, 2), "FromHigh": _inv_txt(price / high52 - 1, 1, "%", 100, plus=True),
                "Fin": fin, "_price": price, "_pe": pe,
                "_perel": ((pe / sector_pe) if (pe is not None and sector_pe) else 99.0)}
    except Exception:
        return None


def inv_card_html(idx, r, res_html, news_h):
    """One Investing card, as HTML. Built in one place so every card looks the same."""
    sec_txt = f' · {_html.escape(r["Sector"])}' if r["Sector"] else ""
    checks = "".join(
        f'<div class="sub">{"✅" if x["ok"] else ("➖" if x["max"] == 0 else "❌")} {_html.escape(x["label"])}: '
        f'<b>{_html.escape(x["shown"])}</b>'
        + (f' <i class="tg">{_html.escape(x["note"])}</i>' if x["note"] else "") + '</div>'
        for x in r["checks"])
    chips = "".join(f"<span>{nm} {r[nm]:.0f}/{mx}</span>" for nm, mx in
                    [("Quality", 35), ("Growth", 25), ("Valuation", 20), ("Dividend", 10), ("Entry", 10)])
    return "".join([
        f'<div class="pick long"><h3>#{idx + 1} {r["Symbol"]}<span class="pill score">{r["Score"]:.0f}/100</span></h3>',
        f'<div class="bar"><i style="width:{min(float(r["Score"]), 100):.0f}%"></i></div>',
        f'<div class="sub">{_html.escape(r["Name"])}{sec_txt}</div>',
        f'<div class="grid"><div>Price<b>{r["Price"]:,.2f}</b></div><div>P/E<b>{r["PE"]}</b></div>'
        f'<div>Price/Book<b>{r["PB"]}</b></div>',
        f'<div>ROE<b>{r["ROE"]}</b></div><div>Debt/Equity<b>{r["DE"]}</b></div>'
        f'<div>Dividend yield<b>{r["Div"]}</b></div>',
        f'<div>5-year return<b>{r["Ret5"]}</b></div><div>200-day average<b>{r["SMA200"]}</b></div>'
        f'<div>From 52-week high<b>{r["FromHigh"]}</b></div></div>',
        f'<div class="sub"><b>Checks: {int(r["ticks"])} of {int(r["tot"])}</b></div>',
        checks,
        res_html,
        news_h,
        f'<div class="chips">{chips}</div>', '</div>'])


def inv_norm(df):
    for c_ in INVEST_COLS:
        if c_ not in df.columns:
            df[c_] = np.nan
    df = df[INVEST_COLS].copy()
    for c_ in ("added", "symbol", "name", "reason"):
        df[c_] = df[c_].fillna("").astype(str)
    for c_ in ("id", "price", "score"):
        df[c_] = pd.to_numeric(df[c_], errors="coerce")
    return df


def inv_load():
    if os.path.exists(INVEST_LIST):
        try:
            return inv_norm(pd.read_csv(INVEST_LIST))
        except Exception:
            pass
    return inv_norm(pd.DataFrame(columns=INVEST_COLS))


def inv_save():
    try:
        st.session_state.investing_list.to_csv(INVEST_LIST, index=False)
    except Exception:
        pass


def inv_add(sym, name, price, score, reason):
    j = st.session_state.investing_list
    nid = int(pd.to_numeric(j["id"], errors="coerce").max() + 1) if len(j) else 1
    new = {"id": nid, "added": now_ist().strftime("%Y-%m-%d"), "symbol": sym, "name": name,
           "price": round(float(price), 2), "score": score, "reason": (reason or "").strip()}
    st.session_state.investing_list = inv_norm(pd.concat([j, pd.DataFrame([new])], ignore_index=True))
    inv_save()


def inv_news_html(sym):
    """The same news section as the other tabs, but only headlines that name this company. When none of the
    fetched headlines names it, the card says so instead of repeating a market story on every card."""
    try:
        news = get_news(sym)
    except Exception:
        news = []
    name = NAMES.get(sym, sym)
    mine = [x for x in (news or []) if _relevant(x.get("title", ""), sym, name)]
    if not mine:
        return ('<div class="why"><b>News</b><div class="sub">No company news found for this stock in the last '
                '48 hours.</div>'
                f'<div class="sub"><a href="{NSE_ANN}" target="_blank" rel="noopener noreferrer">NSE corporate '
                'announcements</a></div></div>')
    h = '<div class="why"><b>News</b>'
    for x in mine[:3]:
        tag = f'<i class="tg">{x["tag"]}</i> ' if x.get("tag") else ""
        h += (f'<div class="nw">{tag}<a href="{_html.escape(x["link"], quote=True)}" target="_blank" '
              f'rel="noopener noreferrer">{_html.escape(x["title"][:110])}</a> '
              f'<span class="sub">{_html.escape(x["source"])}, {ago(x["age_h"])}</span></div>')
    return h + "</div>"


def investing_body():
    """The whole Investing tab. Wrapped by investing_safe() so a failure here can never break the other five tabs."""
    st.markdown('<div class="note">The Investing tab looks for <b>good-quality companies at a reasonable price</b> '
                'to buy in small parts over time and hold for years. It is <b>not</b> a trading signal tab: '
                'no entry, stop or target.</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="warn"><b>Read this first:</b> {_html.escape(INVEST_BANNER)}</div>', unsafe_allow_html=True)
    with st.expander("ℹ️ How the Investing score works", expanded=False):
        st.markdown("""
Every company gets up to **100 points**, from Yahoo fundamentals and 5 years of daily prices:
- **Quality (35):** return on equity above 15% (12), debt-to-equity below 0.5 (8, **skipped for banks and financials** because their debt is their business), profit margin of at least 8% (8), and positive free cash flow (7).
- **Growth (25):** revenue growth positive (13) and profit growth positive (12) over the last 3 to 5 years, from the annual statements. For banks the revenue line is net interest income, because Yahoo has no total revenue for them.
- **Valuation (20):** P/E below 40 (10), and P/E not more than 25% above the median P/E of the other stocks in the same sector in this scan (10). P/E and price-to-book are shown on every card.
- **Dividend and stability (10):** pays a dividend (5), and the price has not fallen more than 50% from its 5-year peak (5).
- **Entry zone (10):** price within 15% of the 200-day average (5), and no more than 10% below the 52-week high (5), so you are not buying at the very top or into a falling market.

When the debt test is skipped for a bank or financial, the quality part is scaled back up to 35 so the score stays comparable. **Any number Yahoo does not give scores 0 for that part and is shown as "data not available". Nothing is guessed.**

**Buy in parts:** enter a total amount and it is split into four equal parts. Buy one part now, then one part in each of the next three months, or bring a later part forward if the price falls 8 to 10% below your first buy. This is a habit helper, not a prediction.
""")
    st.markdown(f'<div class="warn"><b>{_html.escape(INVEST_NOTE)}</b></div>', unsafe_allow_html=True)

    rc = st.columns([1, 3])
    if rc[0].button("Refresh investing data", key="inv_refresh"):
        st.cache_data.clear()
        st.rerun()
    rc[1].caption("Prices are 5 years of daily closes, adjusted for splits and dividends. Prices and fundamentals are "
                  "cached for 12 hours, so this tab is quick after the first load.")

    with st.spinner("Getting 5 years of prices and Yahoo fundamentals (the first load takes about a minute, then it is cached for 12 hours)..."):
        try:
            ipx = fetch_investing_prices(tuple(symbols))
        except Exception as e:
            ipx = {}
            st.error(f"Could not get prices: {e}")
        try:
            ifund = fetch_investing_fundamentals(
                tuple(symbols), tuple((s_, float(ipx[s_][-1])) for s_ in symbols if s_ in ipx))
        except Exception as e:
            ifund = {}
            st.error(f"Could not get fundamentals: {e}")
    if not ipx or not ifund:
        st.warning("Yahoo did not return enough data for the Investing tab. Press Refresh investing data in a minute.")
        return

    # sector median P/E from the stocks in this scan, so "the sector's usual range" is measured, not guessed
    sec_pe = {}
    try:
        buckets = {}
        for s_, f_ in ifund.items():
            if f_.get("sector") and f_.get("pe") and 0 < f_["pe"] < 300:
                buckets.setdefault(f_["sector"], []).append(f_["pe"])
        for k_, v_ in buckets.items():
            if len(v_) >= 3:
                sec_pe[k_] = float(np.median(v_))
    except Exception:
        sec_pe = {}

    rows, skipped = [], []
    for s in symbols:
        try:
            if s not in ipx or s not in ifund:
                skipped.append(s)
                continue
            r = invest_score(s, ipx[s], ifund[s], sec_pe.get(ifund[s].get("sector")))
            if r:
                rows.append(r)
            else:
                skipped.append(s)
        except Exception:
            skipped.append(s)                    # a bad stock is skipped, the scan continues
    df = pd.DataFrame(rows)
    if len(df):
        # equal scores are broken by the cheaper stock first (P/E against the sector median), so the top of
        # the list is the better value among the tied names, not just the first one in the list
        df = df.sort_values(["Score", "ticks", "_perel"], ascending=[False, False, True]).reset_index(drop=True)
    else:
        df = pd.DataFrame()

    good = df[df.Score >= inv_min].head(15) if len(df) else pd.DataFrame()
    if not len(good) and len(df):
        good = df.head(15)
    k = st.columns(4)
    for col, val, lab in zip(k, [len(ipx), len(df), len(good), now_ist().strftime("%H:%M:%S")],
                             ["Stocks with prices", "Scored", f"Score {inv_min}+ (top 15)",
                              "Last updated (IST)"]):
        col.markdown(f'<div class="kpi"><b>{val}</b><span>{lab.upper()}</span></div>', unsafe_allow_html=True)

    # what Yahoo actually gave back, said plainly
    try:
        cov = [("ROE", sum(1 for r in rows if r["ROE"] != "data not available")),
               ("debt-to-equity", sum(1 for r in rows if r["DE"] not in ("data not available", "skipped (bank/financial)"))),
               ("P/E", sum(1 for r in rows if r["PE"] != "data not available")),
               ("revenue history", sum(1 for r in rows if "data not available" not in r["checks"][4]["shown"])),
               ("profit history", sum(1 for r in rows if "data not available" not in r["checks"][5]["shown"])),
               ("free cash flow", sum(1 for r in rows if "data not available" not in r["checks"][3]["shown"]))]
        st.caption(f"Fundamentals Yahoo returned for these {len(rows)} companies: "
                   + " · ".join(f"{nm} {c_}/{len(rows)}" for nm, c_ in cov)
                   + ". Missing numbers score 0 for that part and are shown as data not available.")
    except Exception:
        pass

    st.markdown("##### Top companies for the long term")
    if not len(df):
        st.info("No company could be scored from the data Yahoo returned. Press Refresh investing data in a minute.")
    else:
        st.text_input("Your reason for saving (one line) - used when you press Save on a card below",
                      key="inv_reason", placeholder="e.g. Strong brand, steady 15% growth, good dividend")
        news_html = {}
        try:
            with ThreadPoolExecutor(max_workers=5) as ex:
                futs = {s_: ex.submit(inv_news_html, s_) for s_ in list(good.Symbol)}
                for s_, f in futs.items():
                    try:
                        news_html[s_] = f.result(timeout=10)
                    except Exception:
                        news_html[s_] = ""
        except Exception:
            news_html = {}
        cols = st.columns(3)
        for idx, (_, r) in enumerate(good.iterrows()):
            res = result_soon(r["Symbol"], now_ist().strftime("%Y-%m-%d"), 21)
            if res.get("within"):
                res_html = (f'<div class="warn">Results on {_html.escape(res["date"])}, within 21 days. '
                            f'The price can jump either way on the day.</div>')
            elif res.get("known"):
                res_html = f'<div class="sub">Next results: {_html.escape(res["date"])}</div>'
            else:
                res_html = '<div class="sub">Results date not available from Yahoo. Check NSE before investing.</div>'
            html = inv_card_html(idx, r, res_html, news_html.get(r["Symbol"], ""))
            with cols[idx % 3]:
                st.markdown(html, unsafe_allow_html=True)
                if st.button("Save to my long-term list", key=f"inv_save_{r['Symbol']}_{idx}"):
                    j = st.session_state.investing_list
                    if len(j[j.symbol == r["Symbol"]]):
                        st.warning("Already in your long-term list.")
                    else:
                        inv_add(r["Symbol"], r["Name"], r["_price"], r["Score"], st.session_state.get("inv_reason", ""))
                        st.success("Saved to My long-term list below.")
        st.caption("Scores rank companies against each other today. A high score is not a promise: a good company can "
                   "still be a bad buy at the wrong price. News comes from free public sources and can be delayed.")
        with st.expander("All scores"):
            show = ["Symbol", "Score", "ticks", "tot", "Quality", "Growth", "Valuation", "Dividend", "Entry",
                    "PE", "ROE", "DE", "Div", "Ret5"]
            st.dataframe(df[show].rename(columns={"ticks": "Ticks", "tot": "of"}), hide_index=True, width="stretch")
            if skipped:
                st.write(f"Skipped (no data from Yahoo or not enough price history): {', '.join(skipped)}")

        # ---------------------------------------------------- buy in parts helper
        st.markdown("##### 💰 Buy in parts helper")
        st.caption("Four equal parts instead of one big buy: you buy the same amount four times, so a fall gives you a "
                   "cheaper average price. This is a habit helper, not a prediction.")
        pa, pb = st.columns(2)
        psym = pa.selectbox("Stock", list(good.Symbol), key="inv_part_sym")
        pamt = pb.number_input("Total amount to invest (Rs)", 1000, 10000000, 20000, 1000, key="inv_part_amt")
        prow = good[good.Symbol == psym].iloc[0]
        pprice = float(prow["_price"])
        part = pamt / 4.0
        qty = int(part // pprice) if pprice > 0 else 0
        st.markdown(f"**{psym}** at about Rs {pprice:,.2f} · Rs {pamt:,.0f} in total = **4 parts of "
                    f"Rs {part:,.0f}** (about {qty} share{'s' if qty != 1 else ''} a part at today's price)")
        parts_df = pd.DataFrame([
            {"Part": "Part 1", "When": "Now", "Amount (Rs)": round(part), "Shares at today's price": qty},
            {"Part": "Part 2", "When": "In 1 month", "Amount (Rs)": round(part), "Shares at today's price": qty},
            {"Part": "Part 3", "When": "In 2 months", "Amount (Rs)": round(part), "Shares at today's price": qty},
            {"Part": "Part 4", "When": "In 3 months", "Amount (Rs)": round(part), "Shares at today's price": qty},
        ])
        st.dataframe(parts_df, hide_index=True, width="stretch")
        st.markdown(f'<div class="note">Or bring a later part forward if the price falls below your first buy: '
                    f'<b>8% dip = Rs {pprice * 0.92:,.2f}</b>, <b>10% dip = Rs {pprice * 0.90:,.2f}</b>. '
                    f'Shares are only an estimate at today\'s price; your broker will fill at the real price.</div>',
                    unsafe_allow_html=True)

    # -------------------------------------------------------- my long-term list
    st.markdown("##### ⭐ My long-term list")
    j = st.session_state.investing_list
    if len(j):
        show = j[["added", "symbol", "name", "price", "score", "reason"]].rename(columns={
            "added": "Date saved", "symbol": "Symbol", "name": "Company", "price": "Price when saved",
            "score": "Score when saved", "reason": "My reason"})
        st.dataframe(show.sort_values("Date saved", ascending=False), hide_index=True, width="stretch")
        e1, e2 = st.columns([1, 2])
        pick = e1.selectbox("Edit a saved stock", list(j.id.astype(int)), key="inv_edit_id",
                            format_func=lambda i: f'{j[j.id == i].symbol.iloc[0]} ({j[j.id == i].added.iloc[0]})')
        cur = j[j.id == pick]
        txt = e2.text_input("One-line reason", str(cur.reason.iloc[0]) if len(cur) else "", key="inv_edit_reason")
        b1, b2 = st.columns([1, 1])
        if b1.button("Save reason", key="inv_reason_save"):
            jj = st.session_state.investing_list
            jj.loc[jj.id == pick, "reason"] = (txt or "").strip()
            st.session_state.investing_list = inv_norm(jj)
            inv_save()
            st.success("Reason saved.")
        if b2.button("Remove from the list", key="inv_del"):
            st.session_state.investing_list = inv_norm(j[j.id != pick])
            inv_save()
            st.rerun()
    else:
        st.caption("Nothing saved yet. Press Save to my long-term list on a card above.")
    d1, d2 = st.columns(2)
    d1.download_button("Download my long-term list (CSV)", st.session_state.investing_list.to_csv(index=False),
                       "investing_list.csv", "text/csv", key="inv_dl")
    up = d2.file_uploader("Upload my long-term list (CSV)", type="csv", key="inv_up")
    if up is not None and st.button("Load this file", key="inv_load_btn"):
        st.session_state.investing_list = inv_norm(pd.read_csv(up))
        inv_save()
        st.rerun()
    st.caption("Streamlit Cloud can reset saved files when the app restarts, so download this list now and then. "
               + INVEST_NOTE)


def investing_safe():
    """Safety wrapper: an Investing failure shows a message and never breaks the other five tabs."""
    if "investing_list" not in st.session_state:
        st.session_state.investing_list = inv_load()
    try:
        investing_body()
    except Exception as e:
        st.error(f"The investing scan failed: {type(e).__name__}: {e}. Press Refresh investing data in a minute. "
                 f"The other tabs are not affected.")


# ============================================================ SCALP WATCH (seventh tab)
import json as _json


def scalp_window():
    """Scalp Watch shows live cards only between 9:30 AM and 2:45 PM IST on weekdays."""
    n_ = now_ist()
    return n_.weekday() < 5 and dtime(9, 30) <= n_.time() <= dtime(14, 45)


# 1-minute candles straight from Yahoo's chart feed. Long side only, buy-side setups.
# Everything in this section is new. Nothing above it is changed, so the other six tabs keep working.
SCALP_UNIVERSE = """ABB ADANIENT ADANIPORTS AMBUJACEM APOLLOHOSP ASHOKLEY ASIANPAINT AUBANK AUROPHARMA AXISBANK BAJAJ-AUTO BAJAJFINSV
BAJFINANCE BALKRISIND BDL BEL BHARATFORG BHARTIARTL BHEL BOSCHLTD BPCL BRITANNIA CGPOWER CHOLAFIN
CIPLA COALINDIA COFORGE CONCOR CUMMINSIND DABUR DIXON DMART DRREDDY EICHERMOT ETERNAL FEDERALBNK
GODREJCP GODREJPROP GRASIM HAL HAVELLS HCLTECH HDFCAMC HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO HINDUNILVR
ICICIBANK ICICIGI IDFCFIRSTB IGL INDIGO INDUSINDBK INFY IRCTC IRFC ITC JINDALSTEL JIOFIN
JSWENERGY JSWSTEEL KOTAKBANK KPITTECH LICI LODHA LT LUPIN M&M MARUTI MAXHEALTH MAZDOCK
MOTHERSON MPHASIS MUTHOOTFIN NAUKRI NESTLEIND NHPC NTPC OBEROIRLTY OFSS PAYTM PERSISTENT PETRONET
PFC PIDILITIND PIIND POLYCAB POWERGRID PRESTIGE RECLTD RELIANCE RVNL SBICARD SBILIFE SBIN
SHREECEM SHRIRAMFIN SIEMENS SONACOMS SRF SUNPHARMA TATACONSUM TATAPOWER TATASTEEL TCS TECHM TITAN
TORNTPHARM TRENT TVSMOTOR ULTRACEMCO UNITDSPR UNOMINDA UPL VBL WIPRO ZYDUSLIFE TMPV TMCV""".split()
SCALP_NOTICE = ("Scalping needs live prices. This app uses free data that can be delayed by a minute or more, "
                "and refreshes every 1 to 2 minutes. Treat this tab as practice and learning only. "
                "Do not trade real money from it.")
SCALP_STALE_SECS = 120        # a candle older than 2 minutes is "Stale, skip"
SCALP_WORKERS = 14            # Yahoo requests in parallel; keeps the whole pull around 8 seconds
SCALP_MAX_TRADES_DAY = 10     # after this many scalp paper trades in a day, warn about costs


def scalp_charges(buy_val, sell_val, flat=20.0):
    """Estimated NSE intraday (MIS) equity charges for one round trip, in rupees.
    Brokerage is your sidebar figure per order. STT 0.025% on the sell side, NSE transaction charge
    0.00297% of turnover, stamp duty 0.003% on the buy side, SEBI 0.0001% of turnover, GST 18% on
    brokerage + transaction + SEBI. These are estimates, not your broker's bill."""
    try:
        buy_val = float(buy_val)
        sell_val = float(sell_val)
        flat = float(flat)
    except Exception:
        return {"total": 0.0, "brok": 0.0, "stt": 0.0, "other": 0.0}
    if buy_val <= 0 and sell_val <= 0:
        return {"total": 0.0, "brok": 0.0, "stt": 0.0, "other": 0.0}
    brok = 2.0 * max(0.0, flat)
    stt = 0.025 / 100.0 * max(0.0, sell_val)
    exch = 0.00297 / 100.0 * (max(0.0, buy_val) + max(0.0, sell_val))
    stamp = 0.003 / 100.0 * max(0.0, buy_val)
    sebi = 0.0001 / 100.0 * (max(0.0, buy_val) + max(0.0, sell_val))
    gst = 0.18 * (brok + exch + sebi)
    other = exch + stamp + sebi + gst
    return {"total": round(brok + stt + other, 2), "brok": round(brok, 2), "stt": round(stt, 2),
            "other": round(other, 2)}


def scalp_break_even(entry, qty, flat=20.0):
    """The price move, in percent, that just pays the round-trip charges. Solved in three passes."""
    try:
        entry = float(entry)
        qty = float(qty)
    except Exception:
        return np.nan
    if entry <= 0 or qty <= 0:
        return np.nan
    be = 0.0
    for _ in range(3):
        ch = scalp_charges(entry * qty, entry * qty * (1.0 + be / 100.0), flat)
        be = ch["total"] / (entry * qty) * 100.0
    return be


@st.cache_data(ttl=50, show_spinner=False)
def fetch_scalp(symbols):
    """1-minute candles for the last two sessions, one Yahoo request per stock in parallel.
    A stock Yahoo does not answer for is simply skipped, never a crash."""
    out = {}

    def _one(sym):
        for host in ("query1", "query2"):
            url = (f"https://{host}.finance.yahoo.com/v8/finance/chart/{sym}.NS"
                   "?interval=1m&range=2d&includePrePost=false")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; IntradayHunter/5)"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    js = _json.loads(resp.read().decode("utf-8", "replace"))
                res = (js.get("chart") or {}).get("result") or []
                if not res:
                    continue
                res = res[0]
                ts = res.get("timestamp") or []
                q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
                if not ts or not q.get("close"):
                    continue
                df = pd.DataFrame({"Open": q.get("open"), "High": q.get("high"), "Low": q.get("low"),
                                   "Close": q.get("close"), "Volume": q.get("volume")},
                                  index=pd.to_datetime(ts, unit="s", utc=True))
                df = df.dropna(subset=["Close"])
                df = df[df["Close"] > 0]
                if len(df) < 30:
                    continue
                df.index = df.index.tz_convert(IST)
                df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
                for c_ in ("Open", "High", "Low"):
                    df[c_] = pd.to_numeric(df[c_], errors="coerce").fillna(df["Close"])
                df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
                return sym, df
            except Exception:
                continue
        return sym, None

    try:
        with ThreadPoolExecutor(max_workers=SCALP_WORKERS) as ex:
            for sym, df in ex.map(_one, list(symbols)):
                if df is not None:
                    out[sym] = df
    except Exception:
        pass
    return out


@st.cache_data(ttl=50, show_spinner=False)
def scalp_nifty_15():
    """Nifty 50 change over the last 15 one-minute candles, and the time of that last candle."""
    try:
        raw = yf.download("^NSEI", period="1d", interval="1m", auto_adjust=False, progress=False)
        d = clean(raw, "^NSEI", False)
        if d is None or len(d) < 16:
            return np.nan, None
        c = float(d["Close"].iloc[-1])
        c0 = float(d["Close"].iloc[-16])
        if c0 <= 0:
            return np.nan, d.index[-1]
        return (c / c0 - 1) * 100.0, d.index[-1]
    except Exception:
        return np.nan, None


def scalp_score(sym, d, mkt15, P):
    """One buy-side scalp score out of 100 from 1-minute candles.
    A: momentum burst 30, B: direction 25, C: room to move 20, D: tight risk 15, E: market support 10.
    Returns None when the stock cannot be scored (too few candles or a broken price)."""
    days = sorted(set(d.index.date))
    if not days:
        return None
    cur = d[d.index.date == days[-1]]
    if len(cur) < 26:
        return None
    prev = d[d.index.date == days[-2]] if len(days) > 1 else cur.iloc[0:0]
    price = float(cur["Close"].iloc[-1])
    if not np.isfinite(price) or price <= 0:
        return None
    vol = pd.to_numeric(cur["Volume"], errors="coerce").fillna(0.0)
    typ = (cur["High"] + cur["Low"] + cur["Close"]) / 3.0
    cv = vol.cumsum().replace(0, np.nan)
    vwap_s = (typ * vol).cumsum() / cv
    vwap = float(vwap_s.iloc[-1]) if len(vwap_s) and np.isfinite(vwap_s.iloc[-1]) else np.nan
    sma9 = float(cur["Close"].rolling(9).mean().iloc[-1]) if len(cur) >= 9 else np.nan
    hh = bool(cur["High"].iloc[-1] > cur["High"].iloc[-2] > cur["High"].iloc[-3])

    # A. momentum burst: 0.3% or more in the last 5 minutes on 2x the 20-minute average volume
    base = float(cur["Close"].iloc[-6])
    move5 = (price / base - 1.0) * 100.0 if base > 0 else 0.0
    v5 = vol.iloc[-5:]
    v5 = v5[v5 > 0]
    v20 = vol.iloc[-25:-5]
    v20 = v20[v20 > 0]
    v5m = float(v5.mean()) if len(v5) else 0.0
    v20m = float(v20.mean()) if len(v20) else 0.0
    vr = (v5m / v20m) if v20m > 0 else 0.0
    if move5 >= 0.3 and vr >= 2.0:
        p_a = min(30.0, ramp(move5, [0.3, 0.5, 1.0], [16, 24, 30]) * ramp(min(vr, 3.5), [2.0, 3.5], [0.7, 1.0]))
    else:
        p_a = 0.0

    # B. direction: above VWAP, above the 9-period average, and the last 3 candles making higher highs
    p_b = 0.0
    if np.isfinite(vwap) and price > vwap:
        p_b += 8.0
    if np.isfinite(sma9) and price > sma9:
        p_b += 8.0
    if hh:
        p_b += 9.0

    # C. room to move: clear gap to the nearest resistance (today's high or the previous session's high)
    day_high = float(cur["High"].max())
    prev_high = float(prev["High"].max()) if len(prev) else np.nan
    above = [x for x in (day_high, prev_high) if np.isfinite(x) and x > price * 1.0002]
    if above:
        res = min(above)
        room = (res / price - 1.0) * 100.0
        p_c = ramp(room, [0.3, 0.6, 1.2], [12, 17, 20]) if room >= 0.3 else 0.0
    else:
        res = np.nan
        room = np.nan
        p_c = 20.0   # nothing above: at a new high, open air

    # D. tight risk: stop below the low of the last 3 candles, no more than 0.3% away
    stop = float(cur["Low"].iloc[-3:].min())
    risk = price - stop
    risk_pct = (risk / price) * 100.0 if price > 0 else 0.0
    if risk <= 0:
        p_d = 0.0
    elif risk_pct <= 0.3:
        p_d = 15.0
    else:
        p_d = ramp(risk_pct, [0.3, 0.5, 0.8], [15, 7, 0])

    # E. market support: Nifty moving the same way over the last 15 minutes
    m15 = float(mkt15) if mkt15 is not None and np.isfinite(mkt15) else 0.0
    p_e = ramp(m15, [0.0, 0.1, 0.3], [5, 8, 10]) if m15 > 0 else 0.0

    total = p_a + p_b + p_c + p_d + p_e
    target = price + 1.5 * risk
    qty = int(max(0, min(P["risk"] // risk if risk > 0 else 0, P["capital"] * P["lev"] // price)))
    flat = float(P.get("flat", 20.0))
    ch = scalp_charges(price * qty, price * qty, flat) if qty > 0 else {"total": np.nan, "brok": np.nan,
                                                                       "stt": np.nan, "other": np.nan}
    be = scalp_break_even(price, qty, flat)
    tgt_pct = ((target - price) / price) * 100.0 if price > 0 else np.nan
    age = max(0.0, (now_ist() - cur.index[-1]).total_seconds())
    return {
        "Symbol": sym, "Side": "LONG", "LTP": round(price, 2), "Score": round(float(total), 1),
        "AgeSec": int(age), "LastTime": cur.index[-1].strftime("%H:%M"),
        "Move5": round(move5, 2), "VolX": round(vr, 2),
        "Entry": round(price, 2), "Stop": round(stop, 2), "Target": round(target, 2),
        "Risk": round(risk, 2), "RiskPct": round(risk_pct, 2), "Qty": qty,
        "Cost": ch["total"], "CostBrok": ch["brok"], "CostSTT": ch["stt"], "CostOther": ch["other"],
        "BreakEven": be, "TgtPct": tgt_pct,
        "Res": round(res, 2) if np.isfinite(res) else np.nan,
        "RoomPct": round(room, 2) if np.isfinite(room) else np.nan,
        "Burst": round(p_a, 1), "Dir": round(p_b, 1), "Room": round(p_c, 1),
        "Tight": round(p_d, 1), "Mkt": round(p_e, 1),
        "_last": cur.index[-1],
    }


def scalp_check_open(data):
    """Close open Scalp paper trades on 1-minute candles. Same idea as the Intraday check, tighter data."""
    j = st.session_state.journal
    done = 0
    for i in list(j.index[(j.status == "OPEN") & (j.setup == "Scalp")]):
        r = j.loc[i]
        d = data.get(r.symbol)
        if d is None:
            continue
        day = pd.Timestamp(r.date).date()
        dd = d[d.index.date == day]
        if dd.empty:
            continue
        sub = dd[dd.index > pd.Timestamp(f"{r.date} {r.time}", tz=IST)]
        hit = None
        for ts, c in sub.iterrows():
            if float(c.Low) <= float(r.stop):
                hit = (float(r.stop), "STOP", ts)
                break
            if float(c.High) >= float(r.target):
                hit = (float(r.target), "TARGET", ts)
                break
        if hit:
            close_trade(i, hit[0], hit[1], hit[2].strftime("%H:%M"), cfg)
            done += 1
    return done


def _scalp_card(idx, r, replay=False):
    """One Scalp Watch card as HTML. Built as one line: Streamlit shows indented lines as code."""
    pills = ""
    if replay:
        pills += '<span class="pill" style="background:#495a6e">Practice replay, not live</span>'
    if r["AgeSec"] > SCALP_STALE_SECS:
        pills += '<span class="pill" style="background:#e03131">Stale, skip</span>'
    if r["CostHigh"]:
        pills += '<span class="pill" style="background:#f08c00">Costs too high, skip</span>'
    if r["RoomPct"] == r["RoomPct"]:
        room_txt = (f"Room to nearest resistance: {r['RoomPct']:.2f}% (Rs {r['Res']:,.2f})")
    else:
        room_txt = "Room to nearest resistance: none above, at a new high"
    if r["Qty"] > 0 and r["Cost"] == r["Cost"]:
        cost_txt = (f"Cost check: about Rs {r['Cost']:,.0f} for {int(r['Qty'])} shares "
                    f"(brokerage Rs {r['CostBrok']:,.0f}, STT Rs {r['CostSTT']:,.0f}, other Rs {r['CostOther']:,.0f})")
        be_txt = (f"<b>Break-even move needed: {r['BreakEven']:.2f}%</b> · Target move: {r['TgtPct']:.2f}%")
    else:
        cost_txt = "Cost check: not enough shares at your risk amount to trade this one."
        be_txt = "Break-even move needed: not available"
    chips = "".join(f"<span>{nm} {v:.0f}/{mx}</span>" for nm, v, mx in
                    [("Burst", r["Burst"], 30), ("Direction", r["Dir"], 25), ("Room", r["Room"], 20),
                     ("Risk", r["Tight"], 15), ("Market", r["Mkt"], 10)])
    return "".join([
        f'<div class="pick long"><h3>#{idx} {_html.escape(str(r["Symbol"]))}'
        f'<span class="pill score">{r["Score"]:.0f}/100</span>{pills}</h3>',
        f'<div class="bar"><i style="width:{min(max(r["Score"], 0), 100):.0f}%"></i></div>',
        f'<div class="grid"><div>Price<b>{r["LTP"]:,.2f}</b></div><div>Candle age<b>{int(r["AgeSec"])}s</b></div>'
        f'<div>5-min move<b>{r["Move5"]:+.2f}%</b></div>',
        f'<div>Entry<b>{r["Entry"]:,.2f}</b></div><div>Stop<b>{r["Stop"]:,.2f}</b></div>'
        f'<div>Target<b>{r["Target"]:,.2f}</b></div></div>',
        f'<div class="sub">Shares for Rs {scalp_risk:,} risk: <b>{int(r["Qty"])}</b> '
        f'(risk Rs {r["Risk"]:.2f} per share = {r["RiskPct"]:.2f}% of price, target 1.5x the risk)</div>',
        f'<div class="sub">{room_txt}</div>',
        f'<div class="sub">{cost_txt}</div>',
        f'<div class="sub">{be_txt}</div>',
        f'<div class="sub">Latest candle: {r["LastTime"]} IST · volume {r["VolX"]:.1f}x the 20-minute average</div>',
        f'<div class="chips">{chips}</div></div>',
    ])


def _scalp_body():
    st.markdown(f'<div class="warn"><b>Important limits</b><br>{SCALP_NOTICE}</div>', unsafe_allow_html=True)
    n = now_ist()
    win = scalp_window()
    with st.spinner("Getting 1-minute candles from Yahoo..."):
        try:
            data = fetch_scalp(tuple(SCALP_UNIVERSE))
        except Exception as e:
            data = {}
            st.error(f"Could not get 1-minute candles: {type(e).__name__}: {e}")
    mkt15, mkt_time = scalp_nifty_15()
    SP = dict(P)
    SP["risk"] = scalp_risk
    SP["flat"] = flat

    j = st.session_state.journal
    today = n.strftime("%Y-%m-%d")
    n_today = int(len(j[(j.setup == "Scalp") & (j.date == today)]))

    if not data:
        st.warning("No 1-minute candles came back from Yahoo Finance just now. Press Refresh now in a minute. "
                   "Nothing is shown rather than showing old prices as if they were live.")
    rows, skipped = [], []
    for sym, d in data.items():
        try:
            r = scalp_score(sym, d, mkt15, SP)
        except Exception:
            r = None
        if r is None:
            skipped.append(sym)
            continue
        if r["LTP"] < SP["pmin"] or r["LTP"] > SP["pmax"]:
            skipped.append(sym)
            continue
        rows.append(r)
    df = pd.DataFrame(rows) if rows else pd.DataFrame()
    if len(df):
        df = df.sort_values("Score", ascending=False).reset_index(drop=True)
        df["Stale"] = df["AgeSec"] > SCALP_STALE_SECS
        df["CostHigh"] = (df["Qty"] > 0) & (df["TgtPct"] < 2.0 * df["BreakEven"])

    last = max((d.index[-1] for d in data.values()), default=None) if data else None
    last_age = int(max(0.0, (n - last).total_seconds())) if last is not None else 0
    k = st.columns(4)
    for col, val, lab in zip(k, [len(data), (last.strftime("%H:%M:%S") if last is not None else "-"),
                                 f"{last_age} s", n_today],
                             ["Stocks with 1-minute data", "Latest candle (IST)", "Age of latest candle",
                              "Scalp trades today"]):
        col.markdown(f'<div class="kpi"><b>{val}</b><span>{lab.upper()}</span></div>', unsafe_allow_html=True)
    if mkt15 == mkt15:
        st.caption(f"Nifty 50 over the last 15 minutes: {mkt15:+.2f}%"
                   + (f" (last candle {mkt_time.strftime('%H:%M')} IST)" if mkt_time is not None else ""))
    else:
        st.caption("Nifty 15-minute change not available just now, so the market-support points are 0.")
    if not win:
        st.markdown('<div class="note">Scalp Watch only shows live cards between <b>9:30 AM and 2:45 PM IST</b> on '
                    'trading days. It is outside that window now, so nothing here is a live signal.</div>',
                    unsafe_allow_html=True)

    if len(df):
        live_df = df[~df.Stale]
        top = live_df[live_df.Score >= scalp_min].head(5) if win else live_df.head(0)
        if win:
            if len(top):
                cols = st.columns(3)
                for idx, (_, r) in enumerate(top.iterrows(), start=1):
                    with cols[(idx - 1) % 3]:
                        st.markdown(_scalp_card(idx, r.to_dict()), unsafe_allow_html=True)
                        if st.button("Paper trade this", key=f"sc_{r.Symbol}_{idx}"):
                            jj = st.session_state.journal
                            if len(jj[(jj.symbol == r.Symbol) & (jj.status == "OPEN")]):
                                st.warning("Already open.")
                            elif int(r.Qty) < 1:
                                st.warning("Quantity is 0 with your risk and capital settings.")
                            else:
                                add_trade(r.to_dict(), "Scalp",
                                          f"Candle age at entry: {int(r.AgeSec)}s · estimated costs Rs {r.Cost:,.0f}"
                                          f" · break-even {r.BreakEven:.2f}%")
                                st.success(f"Saved {r.Symbol} with setup Scalp. "
                                           f"Profit after estimated costs is in the list below.")
            elif len(live_df):
                st.markdown(f'<div class="warn">Nothing is at score {scalp_min} or more right now. '
                            f'The best live score is {live_df.Score.max():.0f}. Lower the minimum in the sidebar, '
                            f'or wait: a scalp setup is meant to be rare.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="warn">Every stock\'s latest 1-minute candle is older than 2 minutes, so '
                            'nothing is shown as a live signal. That is Yahoo\'s free feed lagging, not a quiet market.</div>',
                            unsafe_allow_html=True)
        stale = df[df.Stale]
        if len(stale) and win:
            with st.expander(f"Stale, skip: {len(stale)} stock(s) with data older than 2 minutes"):
                st.write(", ".join(f"{s} ({int(a)}s)" for s, a in zip(stale.Symbol, stale.AgeSec)))
        with st.expander("Practice replay of the last session (not live, no signals)"):
            st.caption("This is how the cards look, built from the last session's 1-minute candles. The prices are "
                       "old, so every card carries the Stale tag. Nothing here is a signal to act on.")
            rep = df.sort_values("Score", ascending=False).head(5)
            rcols = st.columns(3)
            for idx, (_, r) in enumerate(rep.iterrows(), start=1):
                with rcols[(idx - 1) % 3]:
                    st.markdown(_scalp_card(idx, r.to_dict(), replay=True), unsafe_allow_html=True)
        with st.expander("All scores"):
            show = ["Symbol", "Score", "LTP", "AgeSec", "Move5", "VolX", "RiskPct", "RoomPct", "Qty", "BreakEven",
                    "TgtPct", "Burst", "Dir", "Room", "Tight", "Mkt"]
            st.dataframe(df[show].rename(columns={"AgeSec": "Candle age (s)", "Move5": "5-min move %",
                                                  "VolX": "Volume x", "RiskPct": "Risk %", "RoomPct": "Room %",
                                                  "BreakEven": "Break-even %", "TgtPct": "Target move %"}),
                         hide_index=True, width="stretch")
            if skipped:
                st.write(f"Skipped (price screen or not enough 1-minute candles): {', '.join(sorted(skipped))}")
    else:
        st.markdown('<div class="warn">No stock could be scored from the 1-minute candles that came back. '
                    'That usually means Yahoo answered with too few candles. Press Refresh now in a minute.</div>',
                    unsafe_allow_html=True)

    with st.expander("How the Scalp score works, and what the data really is"):
        st.markdown("""
**Points (out of 100), all from 1-minute candles:**
- **Momentum burst (30):** price moved at least 0.3% in the last 5 minutes on at least 2x the average volume of the 20 minutes before that. Bigger move and bigger volume = more points.
- **Direction (25):** 8 for price above VWAP, 8 for price above the 9-period average, 9 for the last 3 candles making higher highs.
- **Room to move (20):** the gap up to the nearest resistance (today's high, or the previous session's high). At least 0.3% for points; nothing above means open air and full points.
- **Tight risk (15):** stop is below the low of the last 3 candles. Full points when it is 0.3% or less from the entry, fewer as it gets wider.
- **Market support (10):** Nifty moving up over the last 15 minutes.

**Entry, stop, target:** entry is the last price, stop is the last 3-candle low, target is 1.5x the risk.

**Costs:** the break-even move is the price move that just pays the round trip: your brokerage per order from the sidebar (both sides), STT 0.025% on the sell side, NSE transaction charge 0.00297% of turnover, stamp duty 0.003% on the buy, SEBI 0.0001%, and GST 18% on brokerage + transaction + SEBI. A card is marked **Costs too high, skip** when the 1.5x target is less than twice that break-even move.

**The data is the weak part, not the score.** Yahoo's 1-minute candles are free and can run a minute or more behind. Every card shows the age of its latest candle in seconds, and anything older than 2 minutes is marked **Stale, skip** and kept out of the top 5. Yahoo also gives no usable bid/ask for NSE stocks (the bid comes back as zero), so no stock is dropped for a wide spread here. Check the spread in your broker before any real entry.

**Practice only.** No orders are placed. Paper trades from this tab are saved with the setup name Scalp, and their profit is shown after the estimated costs, never before.
""")

    # ---------------------------------------------------- scalp paper trades
    st.markdown("##### Scalp paper trades")
    _j_now = st.session_state.journal
    n_today = int(len(_j_now[(_j_now.setup == "Scalp") & (_j_now.date == today)]))
    if n_today > SCALP_MAX_TRADES_DAY:
        st.markdown(f'<div class="warn"><b>Scalp trades today: {n_today}.</b> More trades usually means more costs. '
                    f'Take a break.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f"**Scalp trades today: {n_today}**")
    if st.button("Check open scalp trades (1-minute candles)", type="primary"):
        if not data:
            st.info("No 1-minute data to check against right now.")
        else:
            n_closed = scalp_check_open(data)
            if n_closed:
                st.success(f"{n_closed} scalp trade(s) closed.")
            else:
                st.info("No open scalp trade hit its stop or target yet.")
    jj = st.session_state.journal
    sc = jj[jj.setup == "Scalp"].copy()
    if len(sc):
        for c_ in ("entry", "stop", "target", "qty", "exit", "gross", "costs", "net", "r", "rank"):
            sc[c_] = pd.to_numeric(sc[c_], errors="coerce")
        op = sc[sc.status == "OPEN"]
        st.markdown(f"**Open scalp trades: {len(op)}**")
        if len(op):
            ltp = {s: float(d.Close.iloc[-1]) for s, d in data.items()}
            o = op[["id", "date", "time", "symbol", "entry", "stop", "target", "qty", "rank", "note"]].copy()
            o["Now"] = o.symbol.map(ltp)
            o["Open P&L before costs"] = ((o.Now - o.entry) * o.qty).round(0)
            st.dataframe(o.rename(columns={"rank": "score"}), hide_index=True, width="stretch")
        cl = sc[sc.status != "OPEN"]
        st.markdown(f"**Closed scalp trades: {len(cl)}**")
        if len(cl):
            m = st.columns(4)
            m[0].metric("Trades", len(cl))
            m[1].metric("Wins after costs", int((cl.net > 0).sum()))
            m[2].metric("Net after costs (Rs)", f"{cl.net.sum():,.0f}")
            m[3].metric("Costs paid (Rs)", f"{cl.costs.sum():,.0f}")
            show = cl.sort_values("id", ascending=False)[["id", "date", "time", "symbol", "entry", "stop", "target",
                                                          "qty", "status", "exit", "gross", "costs", "net", "r", "note"]]
            st.dataframe(show.rename(columns={"gross": "gross before costs", "costs": "estimated costs",
                                              "net": "net after costs", "r": "R after costs"}),
                         hide_index=True, width="stretch")
            st.caption("Net is after the estimated charges (brokerage, STT, exchange, stamp duty, SEBI and GST), "
                       "never before.")
        st.caption("Scalp trades are saved in the same paper journal as the other tabs, with the setup name Scalp. "
                   "Download the journal from the Intraday tab so a restart cannot wipe it.")
    else:
        st.caption("No scalp paper trades yet. Press Paper trade this on a card during the 9:30 AM to 2:45 PM window.")


def scalp_safe():
    """Safety wrapper: a Scalp Watch failure shows a message and never breaks the other six tabs."""
    try:
        _scalp_body()
    except Exception as e:
        st.error(f"The Scalp Watch scan failed: {type(e).__name__}: {e}. Press Refresh now in a minute. "
                 f"The other tabs are not affected.")




main_tabs = st.tabs(["🎯 Intraday", "🌙 BTST Scanner", "🌱 Early Bounce", "📆 Swing", "🏔️ Positional", "💎 Investing", "⚡ Scalp Watch"])
with main_tabs[0]:
    st.fragment(run_every=_run_every)(body)()
with main_tabs[1]:
    st.fragment(btst_body)()
with main_tabs[2]:
    _eb_run_every = ("60s" if eb_every.startswith("1") else "120s") if (auto and market_open()) else None
    st.fragment(run_every=_eb_run_every)(eb_safe)()
with main_tabs[3]:
    # No auto refresh on Swing: it is checked once a day, so a Refresh button is enough.
    st.fragment(swing_safe)()
with main_tabs[4]:
    # No auto refresh on Positional: it is checked once or twice a week, so a Refresh button is enough.
    st.fragment(positional_safe)()
with main_tabs[5]:
    # No auto refresh on Investing: long-term data, cached for 12 hours, so a Refresh button is enough.
    st.fragment(investing_safe)()
with main_tabs[6]:
    # Scalp Watch refreshes on your sidebar choice, and only inside its 9:30 AM to 2:45 PM window.
    _scalp_run_every = ("60s" if scalp_every.startswith("1") else "120s") if (auto and scalp_window()) else None
    st.fragment(run_every=_scalp_run_every)(scalp_safe)()



import time
from dataclasses import dataclass
from datetime import datetime
from collections import deque
import random

import numpy as np
import pandas as pd
import streamlit as st


# =========================
# quiet-field : CVR PoC UI
# Factory + AI Data Center
# =========================

st.set_page_config(page_title="quiet-field", layout="wide")


@dataclass
class Sample:
    ts: datetime
    site: str          # "Factory" or "AI DC"
    v_pu: float
    kw: float
    thd: float
    tap: int
    mode: str          # AUTO / HOLD / MANUAL


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _safe_band(v_series, abs_min=0.95, abs_max=1.02):
    """Conservative: mean ± 2*std, clamped."""
    if len(v_series) < 15:
        return abs_min, min(1.0, abs_max)
    v = np.array(v_series, dtype=float)
    mu, sd = float(v.mean()), float(v.std())
    vmin = _clamp(mu - 2.0 * sd, abs_min, abs_max)
    vmax = _clamp(mu + 2.0 * sd, abs_min, abs_max)
    if vmin >= vmax:
        return abs_min, min(1.0, abs_max)
    return float(round(vmin, 4)), float(round(vmax, 4))


def _vsi(v_series, p_series):
    """
    Voltage Sensitivity Index (VSI) = ΔkW / ΔV(%)
    Lower => more CVR headroom
    """
    if len(v_series) < 25:
        return None
    v = np.array(v_series, dtype=float)
    p = np.array(p_series, dtype=float)
    dv_pct = (float(v.max()) - float(v.min())) * 100.0
    dp = float(p.max()) - float(p.min())
    if dv_pct < 1e-6:
        return None
    return float(dp / dv_pct)


def _ewma_forecast(values, alpha=0.25):
    if len(values) < 5:
        return None
    ew = float(values[0])
    for x in values[1:]:
        ew = alpha * float(x) + (1 - alpha) * ew
    return float(ew)


def _grid_risk(v_now, v_min, thd, ai_volatility):
    """
    Simple risk score for PoC.
    """
    score = 0
    if v_now <= v_min + 0.002:
        score += 2
    if thd >= 6.0:
        score += 1
    if ai_volatility >= 0.65:
        score += 1

    if score <= 0:
        return "LOW"
    if score == 1:
        return "MEDIUM"
    return "HIGH"


def _decide_target(v_now, v_min, v_max, vsi, f_kw, kw_now, step_pu, vsi_th, rise_pct):
    """
    Ramp-based CVR decision.
    - Only ramp down if: VSI indicates headroom + forecast stable + within safe band
    - Otherwise return to nominal
    """
    nominal = min(1.0, v_max)

    # Not enough data => monitor only (return toward nominal gently)
    if vsi is None or f_kw is None:
        if v_now > nominal:
            return float(round(max(nominal, v_now - step_pu), 4)), "RETURN_NOMINAL"
        if v_now < nominal:
            return float(round(min(nominal, v_now + step_pu), 4)), "RETURN_NOMINAL"
        return float(round(v_now, 4)), "MONITOR_ONLY"

    # Stability check
    allowed = kw_now * (1.0 + rise_pct / 100.0)
    stable = f_kw <= allowed

    can_ramp_down = (vsi < vsi_th) and stable and (v_now - step_pu >= v_min)

    if can_ramp_down:
        return float(round(v_now - step_pu, 4)), "RAMP_DOWN"
    # else gently return toward nominal
    if v_now > nominal:
        return float(round(max(nominal, v_now - step_pu), 4)), "RETURN_NOMINAL"
    if v_now < nominal:
        return float(round(min(nominal, v_now + step_pu), 4)), "RETURN_NOMINAL"
    return float(round(v_now, 4)), "HOLD"


def _simulate_next(prev: Sample | None, site: str):
    now = datetime.now()
    if prev is None:
        base_kw = 22000 if site == "Factory" else 28000
        v = random.uniform(0.975, 1.005)
        thd = random.uniform(1.5, 4.5)
        tap = random.randint(6, 10)
        return Sample(now, site, float(round(v, 4)), float(base_kw), float(round(thd, 2)), tap, "AUTO")

    # Site dynamics (rough PoC)
    if site == "Factory":
        kw = _clamp(prev.kw + random.uniform(-250, 250), 12000, 42000)
        ai_vol = 0.25  # lower volatility
        thd = _clamp(prev.thd + random.uniform(-0.2, 0.3), 1.0, 8.0)
    else:
        kw = _clamp(prev.kw + random.uniform(-450, 650), 15000, 55000)
        ai_vol = _clamp(0.55 + random.uniform(-0.1, 0.2), 0.2, 0.95)
        thd = _clamp(prev.thd + random.uniform(-0.3, 0.5), 1.0, 10.0)

    # voltage slightly drops when load increases, with noise
    dv = -(kw - prev.kw) / 300000.0 + random.uniform(-0.0015, 0.0015)
    v = _clamp(prev.v_pu + dv, 0.93, 1.03)

    # tap changes occasionally (for display)
    tap = prev.tap
    if random.random() < 0.08:
        tap = int(_clamp(tap + random.choice([-1, 1]), 1, 16))

    return Sample(now, site, float(round(v, 4)), float(round(kw, 1)), float(round(thd, 2)), tap, "AUTO"), ai_vol


def _money_savings_estimate(kw_now, v_now, target_v, price_per_kwh=0.12):
    """
    Very simple PoC estimate:
    Savings proportional to voltage reduction and load.
    """
    dv = max(0.0, v_now - target_v)
    # assume ~1.5% kW reduction per 1% voltage reduction (placeholder)
    pct = (dv / max(v_now, 1e-6)) * 1.5
    kw_saved = kw_now * pct
    # per hour dollars estimate (kWh = kW * 1h)
    dollars_per_hour = kw_saved * price_per_kwh
    return float(max(0.0, dollars_per_hour))


def _badge(risk: str):
    if risk == "LOW":
        return "🟢 LOW"
    if risk == "MEDIUM":
        return "🟡 MEDIUM"
    return "🔴 HIGH"


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("quiet-field settings")

    site = st.selectbox("Site profile", ["Factory", "AI Data Center"], index=0)

    st.subheader("Control (PoC-safe)")
    step_pu = st.slider("Ramp step (pu)", 0.0005, 0.0100, 0.0020, 0.0005)
    abs_v_min = st.slider("Absolute min voltage (pu)", 0.90, 0.99, 0.95, 0.01)
    abs_v_max = st.slider("Absolute max voltage (pu)", 1.00, 1.05, 1.02, 0.01)
    vsi_th = st.slider("VSI threshold (lower = more conservative)", 0.5, 20.0, 5.0, 0.5)
    rise_pct = st.slider("Allowable forecast load rise (%)", 0.0, 10.0, 2.0, 0.5)

    st.subheader("Commercial assumptions")
    price = st.number_input("Energy price ($/kWh)", min_value=0.01, max_value=1.00, value=0.12, step=0.01)

    st.subheader("Run")
    auto = st.toggle("Auto-run (every 1s)", value=True)
    step_once = st.button("Step once")
    reset = st.button("Reset")


# ---------------- State ----------------
if "samples" not in st.session_state or reset:
    st.session_state.samples = deque(maxlen=360)  # ~6 min at 1s
    st.session_state.rows = deque(maxlen=240)
    st.session_state.alerts = deque(maxlen=50)
    st.session_state.ai_vol = 0.25


# ---------------- Tick ----------------
do_tick = step_once or auto
ai_volatility = st.session_state.ai_vol

if do_tick:
    prev = st.session_state.samples[-1] if len(st.session_state.samples) else None

    sim_out = _simulate_next(prev, site)
    if isinstance(sim_out, tuple):
        s, ai_volatility = sim_out
        st.session_state.ai_vol = ai_volatility
    else:
        s = sim_out

    st.session_state.samples.append(s)

    v_series = [x.v_pu for x in st.session_state.samples]
    p_series = [x.kw for x in st.session_state.samples]

    v_min, v_max = _safe_band(v_series, abs_min=abs_v_min, abs_max=abs_v_max)
    vsi = _vsi(v_series, p_series)
    f_kw = _ewma_forecast(p_series)

    target_v, action = _decide_target(
        v_now=s.v_pu,
        v_min=v_min,
        v_max=v_max,
        vsi=vsi,
        f_kw=f_kw,
        kw_now=s.kw,
        step_pu=step_pu,
        vsi_th=vsi_th,
        rise_pct=rise_pct,
    )

    risk = _grid_risk(s.v_pu, v_min, s.thd, ai_volatility)
    savings_hr = _money_savings_estimate(s.kw, s.v_pu, target_v, price_per_kwh=price)

    # Alerts: decision + meaning (CFO readable)
    if risk == "HIGH":
        st.session_state.alerts.appendleft(
            f"🔴 {datetime.now().strftime('%H:%M:%S')}  Grid risk HIGH → AVR set to HOLD (protect mode)"
        )
    elif action == "RAMP_DOWN":
        st.session_state.alerts.appendleft(
            f"🟢 {datetime.now().strftime('%H:%M:%S')}  Ramp down {step_pu*100:.2f}% → est. ${savings_hr:,.0f}/hr savings"
        )
    elif action == "RETURN_NOMINAL":
        st.session_state.alerts.appendleft(
            f"🟡 {datetime.now().strftime('%H:%M:%S')}  Returning toward nominal (stability / safe band)"
        )

    st.session_state.rows.append({
        "Time": s.ts.strftime("%H:%M:%S"),
        "Site": s.site,
        "Voltage(pu)": s.v_pu,
        "Target(pu)": target_v,
        "kW": s.kw,
        "THD(%)": s.thd,
        "SafeMin(pu)": v_min,
        "SafeMax(pu)": v_max,
        "VSI": None if vsi is None else round(vsi, 2),
        "Forecast(kW)": None if f_kw is None else round(f_kw, 1),
        "AI Volatility": round(ai_volatility, 2),
        "Risk": risk,
        "Action": action,
        "Est $/hr": round(savings_hr, 0),
        "Tap": s.tap,
        "Mode": s.mode
    })


df = pd.DataFrame(list(st.session_state.rows))

# ---------------- UI Layout ----------------
st.title("quiet-field")
st.caption("A Tesla-style CVR/AVR control PoC UI for Factory & AI Data Center (simulation-only).")

tab_cfo, tab_ops, tab_alerts, tab_settings = st.tabs(["CFO View", "Operations", "Alerts", "Details"])

# -------- CFO View --------
with tab_cfo:
    st.subheader("Executive Dashboard")

    if len(df) == 0:
        st.info("Click 'Step once' or enable Auto-run.")
    else:
        last = df.iloc[-1]
        # rollup estimates for demo
        savings_today = float(df["Est $/hr"].fillna(0).sum() / 60.0)  # very rough “today” proxy
        peak_reduction_mw = max(0.0, (last["Voltage(pu)"] - last["Target(pu)"]) * 2.5)  # placeholder MW effect
        risk_badge = _badge(last["Risk"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Savings (demo)", f"${savings_today:,.0f}")
        c2.metric("Peak Reduced (demo)", f"{peak_reduction_mw:.2f} MW")
        c3.metric("Grid Risk", risk_badge)
        c4.metric("Status", "ACTIVE" if last["Action"] in ("RAMP_DOWN", "HOLD", "RETURN_NOMINAL") else "MONITOR")

        st.divider()
        st.write("**One-line takeaway**")
        st.success("No CapEx PoC concept: measurable savings + stability guardrails + audit-ready log.")

        st.write("**What changed (last action)**")
        st.code(f"{last['Action']}  |  Voltage {last['Voltage(pu)']:.4f} → Target {last['Target(pu)']:.4f} (pu)  |  Risk={last['Risk']}")

# -------- Ops --------
with tab_ops:
    st.subheader("Real-time Voltage Control")

    if len(df) >= 2:
        chart_df = df[["Time", "Voltage(pu)", "Target(pu)"]].set_index("Time")
        st.line_chart(chart_df, height=340)

    colA, colB, colC, colD, colE = st.columns(5)
    if len(df) > 0:
        last = df.iloc[-1]
        colA.metric("Voltage (pu)", f"{last['Voltage(pu)']:.4f}")
        colB.metric("Target (pu)", f"{last['Target(pu)']:.4f}")
        colC.metric("Load (kW)", f"{last['kW']:.0f}")
        colD.metric("Safe Band", f"{last['SafeMin(pu)']:.4f} ~ {last['SafeMax(pu)']:.4f}")
        colE.metric("Tap / Mode", f"{int(last['Tap'])} / {last['Mode']}")

    st.divider()
    st.subheader("Operational Log (latest 30)")
    st.dataframe(df.tail(30), use_container_width=True, height=360)

# -------- Alerts --------
with tab_alerts:
    st.subheader("Actionable Alerts (decision + meaning)")
    alerts = list(st.session_state.alerts)
    if not alerts:
        st.info("No alerts yet. Run a few steps.")
    else:
        for a in alerts[:12]:
            st.write(a)

    st.caption("Design principle: alerts describe WHAT the system decided and WHY, not just raw sensor alarms.")

# -------- Details --------
with tab_settings:
    st.subheader("PoC Notes")
    st.write(
        """
- This is a simulation-only UI meant to validate UX + decision logging.
- Next step: swap the simulator with a real AVR adapter (Modbus/DNP3) on an edge agent.
- Keep the UI the same across vendors: hardware-neutral control OS.
        """
    )
    st.write("**Current repo is intentionally simple (no folders/imports) to avoid Streamlit Cloud path issues.**")


# ---------------- Auto rerun ----------------
if auto:
    time.sleep(1)
    st.rerun()

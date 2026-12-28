"""Run with python -m streamlit run app.py"""
import math
import os

from space_client import SPACE, call as api_call
import streamlit as st

st.set_page_config(page_title="Engine Monitor", page_icon="⚙", layout="wide")
API = SPACE
FIELDS = {
    "engine_rpm": "Engine speed (RPM)",
    "fuel_pressure": "Fuel pressure",
    "lub_oil_pressure": "Lubricating oil pressure",
    "coolant_pressure": "Coolant pressure",
    "lub_oil_temp": "Lubricating oil temperature",
    "coolant_temp": "Coolant temperature",
}
EXAMPLES = {
    "Engine 1": (1200, 6.5, 3.2, 2.1, 85, 92),
    "Engine 2": (1800, 8.4, 2.1, 1.5, 105, 110),
    "Engine 3": (900, 5.8, 4.2, 2.8, 78, 85),
}


def reset():
    for name, number in zip(FIELDS, EXAMPLES[st.session_state.example]):
        st.session_state[name] = float(number)
    st.session_state.pop("result", None)


def call(path, reading=None):
    try:
        return api_call(API, path, reading)
    except PermissionError as exc:
        raise ValueError(str(exc)) from None


def predict(reading):
    result = call("/predict", reading)
    p, t, label = (result.get(k) for k in ("probability_class_1", "threshold", "predicted_class"))
    if not (all(type(v) in (float, int) and 0 <= v <= 1 for v in (p, t))
            and type(label) is int and label == int(p >= t)
            and result.get("model_version") and result.get("promotion_run_id")):
        raise ValueError("Inconsistent prediction response. Check the API version and decision rule.")
    return result


def gauge(p=None, t=None):
    def point(v, radius):
        a = math.pi * (1 - v)
        return f"{160 + radius*math.cos(a):.2f},{155 - radius*math.sin(a):.2f}"
    arc = "M36 155 A124 124 0 0 1 284 155"
    content = f'<path d="{arc}" fill="none" stroke="#e0e7ec" stroke-width="17"/>'
    for i in range(21):
        content += f'<polyline points="{point(i/20,109)} {point(i/20,100 if i%5==0 else 105)}" stroke="#95a6b5" stroke-width="1.6"/>'
    if p is not None:
        content += f'<path d="{arc}" fill="none" stroke="#147874" pathLength="100" stroke-dasharray="{100*p} 101" stroke-width="17"/>'
        content += f'<polyline points="{point(t,113)} {point(t,140)}" stroke="#e56830" stroke-width="4"/>'
    score = "—" if p is None else f"{p:.2%}"
    st.html(f"""<div style="max-width:330px;margin:auto;background:#ffffff;border-radius:16px">
    <svg viewBox="0 0 320 190" role="img" aria-label="Class 1 probability {score}" style="width:100%;font-family:sans-serif;fill:#132e42">
    {content}<text x="160" y="133" text-anchor="middle" font-weight="700" font-size="34">{score}</text>
    <text x="160" y="155" text-anchor="middle" font-size="13">Class 1 probability</text>
    <text x="36" y="178" text-anchor="middle" font-size="12">0%</text>
    <text x="284" y="178" text-anchor="middle" font-size="12">100%</text></svg></div>""")


if "example" not in st.session_state:
    st.session_state.example = "Engine 1"
    reset()

st.html("""<style>
.stMainBlockContainer {max-width:1120px;padding-top:3.3rem;padding-bottom:2rem}
[data-testid="stBaseButton-primary"] {background:#12736f!important;border:1px solid #12736f!important;color:white!important;font-weight:bold}
[data-testid="stBaseButton-primary"]:hover {background:#0d5554!important}
</style>
<div style="background:#102c40;color:white;padding:22px 28px;border-radius:16px;border-left:6px solid #ef824d">
<svg viewBox="0 0 260 92" style="float:right;width:24%;max-width:240px" aria-hidden="true">
<path d="M0 24H260 M0 46H260 M0 68H260" stroke="#36576a" stroke-dasharray="3 6"/>
<path d="M2 54H34L47 40L59 60L78 12L93 83L111 36L126 54H146L157 42L170 61L188 22L203 71L220 40L232 54H254" stroke="#7bdace" stroke-width="3" stroke-linejoin="round" fill="none"/>
<circle cx="254" cy="54" r="5" fill="#ef824d"/></svg>
<div style="font-size:11px;font-weight:700;letter-spacing:2.5px;color:#97e0d2">PREDICTIVE MAINTENANCE &nbsp; / &nbsp; MODEL DEMO</div>
<div style="font-size:32px;font-weight:700;letter-spacing:-1px;margin-top:3px">Engine condition monitor</div>
<div style="font-size:15px;color:#dbe8ef">Enter six sensor readings to see how the model classifies an engine.</div></div>""")
if not os.getenv("ENGINE_SPACE_TOKEN", "").strip():
    st.warning("Setup required. Add ENGINE_SPACE_TOKEN to the frontend Space secrets, then restart.")
    st.stop()

status, refresh = st.columns([4, 1])
if refresh.button("Refresh API", width="stretch"):
    st.session_state.pop("version", None)
    st.session_state.pop("result", None)
if "version" not in st.session_state:
    try:
        with st.spinner("Connecting to the prediction service…"):
            health = call("/health")
        if health.get("status") != "ready" or not str(health.get("model_version", "")).isdigit():
            raise ValueError("Model is not ready.")
        st.session_state.version = str(health["model_version"])
    except ValueError as error:
        status.error(str(error))
        st.caption("The service may be starting. Try Refresh API when the backend is running.")
        st.stop()
version = st.session_state.version
status.caption(f"Model v{version}   ·   FastAPI on Hugging Face   ·   Six sensor inputs")

left, right = st.columns([1.3, 1], gap="medium")
with left, st.container(border=True):
    st.subheader("Sensor readings")
    st.selectbox("Start from an example", list(EXAMPLES), key="example", on_change=reset)
    readings = {}
    for i, (key, label) in enumerate(FIELDS.items()):
        if i % 2 == 0:
            columns = st.columns(2)
        readings[key] = columns[i % 2].number_input(
            label, key=key, min_value=0.0 if i == 0 else None, step=1.0 if i == 0 else 0.1,
            format="%.2f")
    st.caption("Use the same pressure and temperature units as the training data.")
    run, clear = st.columns([2, 1])
    submit = run.button("Predict condition", type="primary", width="stretch")
    clear.button("Reset", on_click=reset, width="stretch")

with right, st.container(border=True):
    st.subheader("Prediction")
    if submit:
        st.session_state.pop("result", None)
        try:
            with st.spinner("Scoring the reading…"):
                result = predict(readings)
                if str(result["model_version"]) != version:
                    raise ValueError("The model changed. Refresh the API and run again.")
                st.session_state.result = (readings.copy(), result)
        except ValueError as error:
            st.error(str(error))
    saved = st.session_state.get("result")
    if saved and (readings != saved[0] or str(saved[1]["model_version"]) != version):
        st.session_state.pop("result")
        saved = None
    if saved:
        result = saved[1]
        p, t = result["probability_class_1"], result["threshold"]
        gauge(p, t)
        label = result["predicted_class"]
        explanation = "at or above" if label else "below"
        st.html(f"""<div style="padding:14px 18px;border-radius:10px;background:#e8f5f2;color:#105953">
        <b style="font-size:22px">Class {label}</b><br>
        The score is {explanation} the <b style="color:#a43d11">{t:.2%}</b> decision threshold.</div>""")
        st.caption(f"Model v{version}  ·  The orange marker shows the threshold.")
        with st.expander("Reading and scores"):
            st.json({"readings": saved[0], "score": p, "threshold": t, "class": label})
    else:
        gauge()
        st.info("Select Predict condition to score these readings.")
        st.caption("The API returns class 1 when the score reaches or exceeds the saved threshold.")
st.caption("Only submit non-sensitive sample readings. For demonstration only. Class labels follow the trained model. Do not use this result alone to make maintenance decisions.")

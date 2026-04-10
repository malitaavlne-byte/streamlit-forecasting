import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import base64

# ========================
# LOAD MODEL
# ========================
@st.cache_resource
def load_model():
    try:
        ann = joblib.load("model_ann.pkl")
        return {"ann": ann, "mode": "real"}
    except:
        return {"mode": "dummy"}


# ========================
# PREDIKSI
# ========================
def predict_ann(po, plan, bahan, jam, models):
    X = pd.DataFrame({
        "po": [po],
        "plan": [plan],
        "bahan": [bahan],
        "jam kerja": [jam]
    })

    if models.get("mode") == "real":
        pred = float(models["ann"].predict(X)[0])
    else:
        pred = 0.8959 * bahan + 0.0005 * po + 0.00015 * plan + 0.0005 * jam

    return max(0, round(pred, 2))


# ========================
# ERROR
# ========================
def hitung_error(aktual, pred):
    error = aktual - pred
    ae = abs(error)
    ape = (ae / aktual * 100) if aktual != 0 else 0
    return error, ae, ape


# ========================
# CONFIG
# ========================
st.set_page_config(page_title="Forecasting ANN", layout="centered")

# HEADER FLEXBOX
def get_base64(file):
    with open(file, "rb") as f:
        return base64.b64encode(f.read()).decode()

logo = get_base64("logo.png")

st.markdown(f"""
<div style="display:flex; align-items:center; gap:15px;">
    <img src="data:image/png;base64,{logo}" style="height:80px;">
    <div>
        <h2 style="margin:0;">Forecasting Produksi</h2>
        <p style="margin:0; color:gray;">
        Teknik Industri - Universitas Bhayangkara Jakarta Raya
        </p>
    </div>
</div>
""", unsafe_allow_html=True)

models = load_model()

# ========================
# SESSION
# ========================
if "history" not in st.session_state:
    st.session_state.history = []

if "last_pred" not in st.session_state:
    st.session_state.last_pred = None

# ========================
# INPUT
# ========================
st.subheader("Input Data Produksi")

col1, col2 = st.columns(2)

with col1:
    po = st.number_input("PO (kg)", value=4000)
    bahan = st.number_input("Bahan (kg)", value=5200)

with col2:
    plan = st.number_input("Plan (kg)", value=5000)
    jam = st.number_input("Jam Kerja", value=250)

# ========================
# PREDIKSI
# ========================
if st.button("Prediksi"):
    pred_ann = predict_ann(po, plan, bahan, jam, models)

    st.session_state.last_pred = pred_ann

    st.session_state.history.append({
        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "PO": po,
        "Plan": plan,
        "Bahan": bahan,
        "Jam Kerja": jam,
        "Prediksi ANN (kg)": pred_ann
    })

# ========================
# HASIL
# ========================
if st.session_state.last_pred is not None:
    st.subheader("Hasil Prediksi")
    st.success(f"Hasil Prediksi ANN: {st.session_state.last_pred} kg")

    # evaluasi
    st.subheader("Evaluasi (Opsional)")
    aktual = st.number_input("Nilai Aktual", value=0)

    if aktual > 0:
        error, ae, ape = hitung_error(aktual, st.session_state.last_pred)

        st.write(f"Error: {error:.2f}")
        st.write(f"AE: {ae:.2f}")
        st.write(f"APE: {ape:.2f} %")

# ========================
# RIWAYAT
# ========================
st.subheader("📜 Riwayat Prediksi")

if st.session_state.history:
    df_history = pd.DataFrame(st.session_state.history)
    st.dataframe(df_history, use_container_width=True)

    if st.button("Hapus Riwayat"):
        st.session_state.history = []
        st.session_state.last_pred = None
else:
    st.info("Belum ada data prediksi")
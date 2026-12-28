from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import tensorflow as tf
from pytorch_tabnet.tab_model import TabNetClassifier

# =========================================================
# PAGE CONFIG & THEME
# =========================================================
st.set_page_config(
    page_title="Hotel Cancellation Analytics",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
    --wine: #681B26;
    --wine-dark: #45111A;
    --wine-soft: #F5E9EB;
}
.stApp { background: #FAF8F8; }
header[data-testid="stHeader"] { background: rgba(250,248,248,0.95); }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #681B26 0%, #45111A 100%);
}
section[data-testid="stSidebar"] * { color: #FFFFFF !important; }
section[data-testid="stSidebar"] div[data-baseweb="select"] * {
    color: #222222 !important;
}
section[data-testid="stSidebar"] button {
    border-color: rgba(255,255,255,.35) !important;
}
.main-header {
    background: linear-gradient(105deg, #45111A 0%, #681B26 65%, #87313D 100%);
    padding: 1.35rem 1.6rem;
    border-radius: 14px;
    color: white;
    margin-bottom: 1.2rem;
}
.main-header h1 { color: white; margin: 0; font-size: 1.8rem; }
.main-header p { color: #F5E6E8; margin: .35rem 0 0 0; }
div[data-testid="stMetric"] {
    background: white; border: 1px solid #EADDE0;
    padding: 14px; border-radius: 12px;
}
div.stButton > button[kind="primary"] {
    background: #681B26; border-color: #681B26; color: white;
}
div.stButton > button[kind="primary"]:hover {
    background: #45111A; border-color: #45111A; color: white;
}
h2, h3 { color: #541722; }
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
RESULTS = ROOT / "results"
META_PATH = ART / "metadata" / "feature_metadata.json"
INTEGRATION_PATH = ART / "metadata" / "streamlit_integration.json"

@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource
def load_assets():
    required = [
        ART / "models" / "fnn_model.keras",
        ART / "models" / "tabnet_model.zip",
        ART / "preprocessors" / "preprocessor.joblib",
        META_PATH,
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Artefak belum lengkap: " + ", ".join(missing))

    metadata = load_json(META_PATH)
    preprocessor = joblib.load(ART / "preprocessors" / "preprocessor.joblib")
    fnn = tf.keras.models.load_model(ART / "models" / "fnn_model.keras")
    tabnet = TabNetClassifier()
    tabnet.load_model(str(ART / "models" / "tabnet_model.zip"))
    return metadata, preprocessor, fnn, tabnet

def show_header():
    st.markdown("""
    <div class="main-header">
      <h1>🏨 HOTEL CANCELLATION ANALYTICS</h1>
      <p>Prediksi Pembatalan Reservasi Hotel dengan Feedforward Neural Network dan TabNet</p>
    </div>
    """, unsafe_allow_html=True)

def predict_frame(frame, model_name, assets):
    metadata, preprocessor, fnn, tabnet = assets
    required = metadata["raw_feature_columns"]
    missing = [c for c in required if c not in frame.columns]
    extra = [c for c in frame.columns if c not in required]
    if missing or extra:
        messages = []
        if missing:
            messages.append(f"Kolom kurang: {missing}")
        if extra:
            messages.append(f"Kolom tidak dikenal: {extra}")
        raise ValueError(" | ".join(messages))

    # Susun ulang kolom sesuai urutan training; jangan fit ulang preprocessor.
    raw = frame.loc[:, required].copy()
    transformed = np.asarray(preprocessor.transform(raw), dtype=np.float32)
    if not np.isfinite(transformed).all():
        raise ValueError("Hasil preprocessing mengandung nilai non-finite.")
    if model_name == "FNN":
        probabilities = fnn.predict(transformed, verbose=0).reshape(-1)
    else:
        probabilities = tabnet.predict_proba(transformed)[:, 1]
    threshold = float(metadata.get("threshold", 0.5))
    predictions = (probabilities >= threshold).astype(int)
    result = raw.copy()
    result["model"] = model_name
    result["probability_canceled"] = probabilities
    result["prediction"] = predictions
    result["prediction_label"] = np.where(
        predictions == 1, "Reservasi dibatalkan", "Reservasi tidak dibatalkan"
    )
    return result

def get_reference_data():
    candidates = [
        ART / "shap" / "shap_background_raw.csv",
        ART / "shap" / "shap_explain_samples_raw.csv",
    ]
    frames = []
    for p in candidates:
        if p.exists():
            try:
                frames.append(pd.read_csv(p))
            except Exception:
                pass
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates()

def render_metrics():
    path = RESULTS / "metrics" / "model_comparison_test.csv"
    if not path.exists():
        st.info("File metrik test belum ditemukan di results/metrics/model_comparison_test.csv.")
        return
    metrics = pd.read_csv(path, index_col=0)
    st.subheader("Perbandingan performa pada test set")
    st.dataframe(metrics.style.format("{:.4f}"), use_container_width=True)
    if not metrics.empty:
        numeric = metrics.select_dtypes(include="number")
        if not numeric.empty:
            st.bar_chart(numeric.T, use_container_width=True)

def render_figures():
    mapping = [
        ("Kurva ROC dan Precision-Recall", RESULTS / "figures" / "roc_pr_comparison.png"),
        ("Confusion Matrix", RESULTS / "figures" / "confusion_matrices.png"),
        ("Riwayat Training FNN", RESULTS / "figures" / "fnn_training_history.png"),
        ("Ringkasan SHAP FNN", RESULTS / "figures" / "shap_summary_fnn.png"),
    ]
    found = False
    for title, path in mapping:
        if path.exists():
            found = True
            st.subheader(title)
            st.image(str(path), use_container_width=True)
    if not found:
        st.info("Belum ada gambar eksperimen di results/figures/.")

def make_input_form(metadata, reference):
    numeric_cols = metadata.get("numeric_columns", [])
    categorical_cols = metadata.get("categorical_columns", [])
    values = {}
    with st.form("single_prediction_form"):
        st.caption("Isi nilai fitur reservasi. Kolom mengikuti raw_feature_columns pada metadata notebook.")
        cols = st.columns(2)
        for i, name in enumerate(metadata["raw_feature_columns"]):
            target_col = cols[i % 2]
            with target_col:
                if name in numeric_cols:
                    default = 0.0
                    if name in reference.columns:
                        numeric_values = pd.to_numeric(reference[name], errors="coerce").dropna()
                        if not numeric_values.empty:
                            default = float(numeric_values.median())
                    values[name] = st.number_input(name, value=default, format="%.4f", key=f"single_{name}")
                else:
                    options = []
                    if name in reference.columns:
                        options = reference[name].dropna().astype(str).unique().tolist()
                    if options:
                        values[name] = st.selectbox(name, options=options, key=f"single_{name}")
                    else:
                        values[name] = st.text_input(name, key=f"single_{name}")
        selected_model = st.selectbox("Model prediksi", ["FNN", "TabNet"], key="single_model")
        submitted = st.form_submit_button("Prediksi Reservasi", type="primary", use_container_width=True)
    return submitted, pd.DataFrame([values]), selected_model

def render_shap(metadata):
    st.subheader("Explainable AI – SHAP")
    st.info("Artefak SHAP pada notebook ini menjelaskan model FNN saja. Hasilnya tidak boleh ditafsirkan sebagai penjelasan TabNet.")
    fig_path = RESULTS / "figures" / "shap_summary_fnn.png"
    if fig_path.exists():
        st.image(str(fig_path), use_container_width=True)
    shap_dir = ART / "shap"
    values_path = shap_dir / "fnn_shap_values.npy"
    names_path = shap_dir / "shap_feature_names.json"
    if values_path.exists() and names_path.exists():
        try:
            vals = np.load(values_path)
            names = load_json(names_path)
            if vals.ndim == 3:
                vals = vals[..., 0]
            if vals.ndim == 2 and vals.shape[1] == len(names):
                importance = np.mean(np.abs(vals), axis=0)
                imp = pd.DataFrame({"Feature": names, "Mean |SHAP value|": importance})
                imp = imp.sort_values("Mean |SHAP value|", ascending=False).head(20)
                st.markdown("**20 fitur dengan rata-rata nilai absolut SHAP tertinggi**")
                st.dataframe(imp, use_container_width=True, hide_index=True)
                st.bar_chart(imp.set_index("Feature"), use_container_width=True)
            else:
                st.warning("Dimensi fnn_shap_values.npy tidak cocok dengan shap_feature_names.json.")
        except Exception as e:
            st.warning(f"Artefak SHAP tidak dapat dibaca: {e}")
    else:
        st.warning("File SHAP belum lengkap. Pastikan fnn_shap_values.npy dan shap_feature_names.json tersedia.")

# =========================================================
# LOAD
# =========================================================
show_header()
try:
    assets = load_assets()
    metadata, preprocessor, fnn, tabnet = assets
except Exception as e:
    st.error("Aplikasi belum dapat memuat model dan artefak.")
    st.exception(e)
    st.markdown("""
    **Pastikan struktur folder berikut tersedia:**
    ```text
    artifacts/
    ├── metadata/
    │   ├── feature_metadata.json
    │   └── streamlit_integration.json
    ├── models/
    │   ├── fnn_model.keras
    │   └── tabnet_model.zip
    ├── preprocessors/
    │   └── preprocessor.joblib
    └── shap/
        ├── fnn_shap_values.npy
        ├── shap_background_raw.csv
        ├── shap_explain_samples_raw.csv
        └── shap_feature_names.json
    ```
    """)
    st.stop()

reference = get_reference_data()
threshold = float(metadata.get("threshold", 0.5))
raw_features = metadata["raw_feature_columns"]

# =========================================================
# SIDEBAR - MERAH TUA
# =========================================================
st.sidebar.markdown("## 🏨 HOTEL ANALYTICS")
st.sidebar.caption("FNN • TabNet • Explainable AI")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "NAVIGASI",
    ["Dashboard", "Prediksi Reservasi", "Prediksi Batch CSV",
     "Perbandingan Model", "Explainable AI (SHAP)", "Tentang Proyek"],
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Konfigurasi Model**")
st.sidebar.write(f"Threshold: `{threshold:.2f}`")
st.sidebar.write(f"Jumlah fitur: `{len(raw_features)}`")
st.sidebar.write("Model tersedia: FNN dan TabNet")
st.sidebar.caption("Preprocessor yang tersimpan digunakan tanpa fit ulang.")

# =========================================================
# DASHBOARD
# =========================================================
if page == "Dashboard":
    st.title("Dashboard")
    st.write("Ringkasan proyek klasifikasi pembatalan reservasi hotel.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris dataset setelah deduplikasi", f"{metadata.get('dataset_rows_after_deduplication', 0):,}")
    c2.metric("Fitur input", len(raw_features))
    c3.metric("Model", "2")
    c4.metric("Threshold", f"{threshold:.2f}")
    st.markdown("---")
    render_metrics()
    st.markdown("---")
    st.subheader("Visualisasi eksperimen")
    render_figures()

# =========================================================
# SINGLE PREDICTION
# =========================================================
elif page == "Prediksi Reservasi":
    st.title("Prediksi Reservasi")
    st.write("Masukkan karakteristik reservasi untuk memperkirakan kemungkinan pembatalan.")
    submitted, input_df, model_choice = make_input_form(metadata, reference)
    if submitted:
        try:
            result = predict_frame(input_df, model_choice, assets)
            prob = float(result.loc[0, "probability_canceled"])
            pred = int(result.loc[0, "prediction"])
            if pred == 1:
                st.error("Prediksi: Reservasi berpotensi dibatalkan")
            else:
                st.success("Prediksi: Reservasi diperkirakan tidak dibatalkan")
            a, b = st.columns(2)
            a.metric("Probabilitas pembatalan", f"{prob:.2%}")
            b.metric("Kelas prediksi", "Canceled (1)" if pred else "Not canceled (0)")
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(f"Model: {model_choice} | Threshold: {threshold:.2f}")
            with st.expander("Lihat input yang digunakan"):
                st.dataframe(input_df, use_container_width=True)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")

# =========================================================
# BATCH PREDICTION
# =========================================================
elif page == "Prediksi Batch CSV":
    st.title("Prediksi Batch CSV")
    st.write("Unggah CSV berisi fitur mentah. CSV tidak boleh menyertakan kolom target `is_canceled`.")
    st.download_button(
        "Unduh template CSV",
        data=(reference.reindex(columns=raw_features).head(5).to_csv(index=False) if not reference.empty else pd.DataFrame(columns=raw_features).to_csv(index=False)),
        file_name="batch_prediction_template.csv",
        mime="text/csv",
    )
    model_choice = st.selectbox("Pilih model", ["FNN", "TabNet"], key="batch_model")
    uploaded = st.file_uploader("Unggah file CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            st.write("Pratinjau data")
            st.dataframe(batch.head(), use_container_width=True)
            if "is_canceled" in batch.columns:
                st.error("Kolom target `is_canceled` harus dihapus dari file input.")
            else:
                if st.button("Jalankan Prediksi Batch", type="primary"):
                    result = predict_frame(batch, model_choice, assets)
                    st.success(f"Prediksi selesai untuk {len(result):,} baris.")
                    st.dataframe(result, use_container_width=True)
                    st.download_button(
                        "Unduh hasil prediksi",
                        data=result.to_csv(index=False).encode("utf-8"),
                        file_name=f"hasil_prediksi_{model_choice.lower()}.csv",
                        mime="text/csv",
                    )
        except Exception as e:
            st.error(f"File CSV tidak dapat diproses: {e}")

# =========================================================
# MODEL COMPARISON
# =========================================================
elif page == "Perbandingan Model":
    st.title("Perbandingan Model")
    st.write("Perbandingan FNN dan TabNet berdasarkan hasil evaluasi test set dari notebook.")
    render_metrics()
    st.markdown("---")
    render_figures()

# =========================================================
# SHAP
# =========================================================
elif page == "Explainable AI (SHAP)":
    st.title("Explainable AI")
    render_shap(metadata)

# =========================================================
# ABOUT
# =========================================================
elif page == "Tentang Proyek":
    st.title("Tentang Proyek")
    st.markdown("""
    **Judul penelitian**

    Analisis Perbandingan Feedforward Neural Network dan TabNet untuk Klasifikasi Pembatalan Reservasi Hotel Menggunakan Explainable AI.

    **Dataset:** Hotel Booking Demand dari Kaggle.

    **Target:** `is_canceled`
    - `0`: Reservasi tidak dibatalkan.
    - `1`: Reservasi dibatalkan.

    **Model yang dibandingkan:**
    - Feedforward Neural Network (FNN)
    - TabNet

    **Preprocessing:** imputasi nilai hilang, standardisasi fitur numerik, dan one-hot encoding fitur kategorikal. Preprocessor yang sama-sama disimpan dari notebook digunakan untuk prediksi; aplikasi tidak melakukan fit ulang.

    **Explainable AI:** SHAP digunakan untuk menjelaskan prediksi/perilaku FNN. Artefak SHAP pada proyek ini bukan penjelasan TabNet.

    **Pencegahan data leakage:** `reservation_status` dan `reservation_status_date` dikeluarkan dari fitur.
    """)
    with st.expander("Metadata eksperimen"):
        st.json(metadata)
    if INTEGRATION_PATH.exists():
        with st.expander("Kontrak integrasi Streamlit"):
            st.json(load_json(INTEGRATION_PATH))

st.markdown("---")
st.caption("Hotel Cancellation Analytics | Hasil prediksi merupakan estimasi model berdasarkan data dan konfigurasi eksperimen.")

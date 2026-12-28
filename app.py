from pathlib import Path
import json
import sys
import importlib.util
import warnings

import streamlit as st

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Hotel Cancellation Analytics",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. DEPENDENCY IMPORTS AND DIAGNOSTICS
# ============================================================

# Diagnostik khusus joblib.
# Jika import gagal, aplikasi menampilkan penyebab aslinya.
try:
    import joblib
except Exception as error:
    st.error("Gagal mengimpor library joblib.")
    st.write("Python version:", sys.version)
    st.write("Python executable:", sys.executable)

    try:
        st.write(
            "Joblib module location:",
            importlib.util.find_spec("joblib")
        )
    except Exception as diagnostic_error:
        st.write("Diagnostic error:", str(diagnostic_error))

    st.exception(error)
    st.stop()

# Import dependency utama lainnya.
try:
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    from pytorch_tabnet.tab_model import TabNetClassifier

except Exception as error:
    st.error("Gagal mengimpor salah satu dependency aplikasi.")
    st.write("Python version:", sys.version)
    st.write("Python executable:", sys.executable)
    st.exception(error)
    st.stop()


# ============================================================
# 3. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"

METADATA_PATH = (
    ARTIFACTS / "metadata" / "feature_metadata.json"
)

INTEGRATION_PATH = (
    ARTIFACTS / "metadata" / "streamlit_integration.json"
)

FNN_PATH = (
    ARTIFACTS / "models" / "fnn_model.keras"
)

TABNET_PATH = (
    ARTIFACTS / "models" / "tabnet_model.zip"
)

PREPROCESSOR_PATH = (
    ARTIFACTS / "preprocessors" / "preprocessor.joblib"
)

SHAP_DIR = ARTIFACTS / "shap"

METRICS_PATH = (
    RESULTS / "metrics" / "model_comparison_test.csv"
)

FIGURE_DIR = RESULTS / "figures"


# ============================================================
# 4. CUSTOM CSS - DARK RED THEME
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #FAF8F8;
    }

    .main-header {
        background: linear-gradient(
            110deg,
            #45111A 0%,
            #681B26 60%,
            #87313D 100%
        );
        padding: 28px 32px;
        border-radius: 14px;
        margin-bottom: 25px;
        color: white;
    }

    .main-header h1 {
        color: white;
        font-size: 29px;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .main-header p {
        color: #F3DDE0;
        font-size: 14px;
        margin-bottom: 0;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #681B26 0%,
            #45111A 100%
        );
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    section[data-testid="stSidebar"]
    div[data-baseweb="select"] * {
        color: #222222;
    }

    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.25);
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #EADDE0;
        padding: 16px;
        border-radius: 12px;
    }

    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {
        background-color: #681B26;
        border-color: #681B26;
        color: white;
    }

    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {
        background-color: #45111A;
        border-color: #45111A;
        color: white;
    }

    h1, h2, h3 {
        color: #541722;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 10px;
    }

    .footer {
        text-align: center;
        color: #777777;
        font-size: 12px;
        padding: 20px 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 5. HEADER
# ============================================================

st.markdown(
    """
    <div class="main-header">
        <h1>🏨 HOTEL CANCELLATION ANALYTICS</h1>
        <p>
            Hotel Booking Cancellation Prediction
            using Feedforward Neural Network and TabNet
            with Explainable AI
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 6. LOAD AND VALIDATE METADATA
# ============================================================

@st.cache_data
def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan: {METADATA_PATH}"
        )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    required_keys = [
        "raw_feature_columns",
        "numeric_columns",
        "categorical_columns",
        "threshold",
        "transformed_feature_count"
    ]

    for key in required_keys:
        if key not in metadata:
            raise KeyError(
                f"Metadata tidak memiliki key wajib: {key}"
            )

    raw_columns = metadata["raw_feature_columns"]
    numeric_columns = metadata["numeric_columns"]
    categorical_columns = metadata["categorical_columns"]

    if not isinstance(raw_columns, list) or not raw_columns:
        raise ValueError(
            "raw_feature_columns harus berupa list "
            "dan tidak boleh kosong."
        )

    if len(raw_columns) != len(set(raw_columns)):
        raise ValueError(
            "Terdapat nama fitur duplikat pada raw_feature_columns."
        )

    if not isinstance(numeric_columns, list):
        raise ValueError(
            "numeric_columns harus berupa list."
        )

    if not isinstance(categorical_columns, list):
        raise ValueError(
            "categorical_columns harus berupa list."
        )

    if set(numeric_columns) & set(categorical_columns):
        raise ValueError(
            "Ada fitur yang terdaftar sebagai numerik "
            "dan kategorikal sekaligus."
        )

    defined_columns = (
        set(numeric_columns) | set(categorical_columns)
    )

    undefined_columns = (
        set(raw_columns) - defined_columns
    )

    if undefined_columns:
        raise ValueError(
            "Tipe fitur belum didefinisikan: "
            f"{sorted(undefined_columns)}"
        )

    extra_defined_columns = (
        defined_columns - set(raw_columns)
    )

    if extra_defined_columns:
        raise ValueError(
            "Metadata memiliki fitur yang tidak terdapat "
            "dalam raw_feature_columns: "
            f"{sorted(extra_defined_columns)}"
        )

    threshold = float(metadata["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold harus berada pada rentang 0 sampai 1."
        )

    transformed_feature_count = int(
        metadata["transformed_feature_count"]
    )

    if transformed_feature_count <= 0:
        raise ValueError(
            "transformed_feature_count harus lebih besar dari nol."
        )

    metadata["threshold"] = threshold
    metadata["transformed_feature_count"] = (
        transformed_feature_count
    )

    return metadata


# ============================================================
# 7. LOAD MODEL AND PREPROCESSOR
# ============================================================

@st.cache_resource
def load_models():

    required_files = [
        FNN_PATH,
        TABNET_PATH,
        PREPROCESSOR_PATH
    ]

    missing_files = [
        str(path.relative_to(ROOT))
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "File artefak belum lengkap:\n"
            + "\n".join(missing_files)
        )

    # Load fitted preprocessor.
    preprocessor = joblib.load(
        PREPROCESSOR_PATH
    )

    # Load trained FNN model.
    fnn_model = tf.keras.models.load_model(
        FNN_PATH,
        compile=False
    )

    # Load trained TabNet model.
    tabnet_model = TabNetClassifier()

    tabnet_model.load_model(
        str(TABNET_PATH)
    )

    return (
        preprocessor,
        fnn_model,
        tabnet_model
    )


# ============================================================
# 8. LOAD REFERENCE DATA
# ============================================================

@st.cache_data
def load_reference_data():

    reference_files = [
        SHAP_DIR / "shap_background_raw.csv",
        SHAP_DIR / "shap_explain_samples_raw.csv"
    ]

    frames = []

    for path in reference_files:

        if not path.exists():
            continue

        try:
            frame = pd.read_csv(path)

            if not frame.empty:
                frames.append(frame)

        except Exception as error:
            warnings.warn(
                f"Gagal membaca {path.name}: {error}"
            )

    if not frames:
        return pd.DataFrame()

    reference_data = pd.concat(
        frames,
        ignore_index=True
    )

    reference_data = (
        reference_data
        .drop_duplicates()
        .reset_index(drop=True)
    )

    return reference_data


# ============================================================
# 9. LOAD MODEL METRICS
# ============================================================

@st.cache_data
def load_metrics():

    if not METRICS_PATH.exists():
        return None

    metrics = pd.read_csv(
        METRICS_PATH
    )

    if metrics.empty:
        return None

    # Hapus kolom indeks otomatis jika tersedia.
    unnamed_columns = [
        column
        for column in metrics.columns
        if str(column).lower().startswith("unnamed:")
    ]

    if unnamed_columns:
        metrics = metrics.drop(
            columns=unnamed_columns
        )

    return metrics


# ============================================================
# 10. PREPROCESSING AND PREDICTION
# ============================================================

def prepare_input_data(
    input_data,
    metadata
):

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError(
            "Input prediksi harus berupa pandas DataFrame."
        )

    if input_data.empty:
        raise ValueError(
            "Data input tidak boleh kosong."
        )

    raw_columns = metadata["raw_feature_columns"]

    missing_columns = [
        column
        for column in raw_columns
        if column not in input_data.columns
    ]

    extra_columns = [
        column
        for column in input_data.columns
        if column not in raw_columns
    ]

    if missing_columns:
        raise ValueError(
            "Kolom input belum lengkap:\n"
            + ", ".join(missing_columns)
        )

    if extra_columns:
        raise ValueError(
            "Terdapat kolom yang tidak dikenal:\n"
            + ", ".join(extra_columns)
        )

    # Samakan urutan fitur dengan saat training.
    raw_data = input_data.loc[
        :,
        raw_columns
    ].copy()

    # Periksa nilai kosong.
    missing_summary = (
        raw_data.isna()
        .sum()
        .loc[lambda values: values > 0]
    )

    if not missing_summary.empty:
        raise ValueError(
            "Input memiliki nilai kosong:\n"
            f"{missing_summary.to_dict()}"
        )

    # Pastikan kolom numerik dapat dikonversi.
    for column in metadata["numeric_columns"]:

        try:
            raw_data[column] = pd.to_numeric(
                raw_data[column],
                errors="raise"
            )

        except Exception:
            raise ValueError(
                f"Kolom numerik '{column}' "
                "mengandung nilai non-numerik."
            )

    return raw_data


def transform_input(
    raw_data,
    metadata,
    preprocessor
):

    transformed = preprocessor.transform(
        raw_data
    )

    # Menangani output sparse matrix dari OneHotEncoder.
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed,
        dtype=np.float32
    )

    if transformed.ndim != 2:
        raise ValueError(
            "Hasil preprocessing harus berupa matriks "
            "dua dimensi."
        )

    expected_features = (
        metadata["transformed_feature_count"]
    )

    if transformed.shape[1] != expected_features:
        raise ValueError(
            "Jumlah fitur hasil preprocessing tidak sesuai metadata. "
            f"Expected={expected_features}, "
            f"Actual={transformed.shape[1]}"
        )

    if not np.isfinite(transformed).all():
        raise ValueError(
            "Hasil preprocessing mengandung nilai tidak valid."
        )

    return transformed


def get_fnn_probabilities(
    fnn_model,
    transformed
):

    output = fnn_model.predict(
        transformed,
        verbose=0
    )

    output = np.asarray(output)

    # Output sigmoid: (n_samples, 1)
    if output.ndim == 2 and output.shape[1] == 1:
        probabilities = output[:, 0]

    # Output softmax: (n_samples, 2)
    elif output.ndim == 2 and output.shape[1] == 2:
        probabilities = output[:, 1]

    # Output satu dimensi.
    elif output.ndim == 1:
        probabilities = output

    else:
        raise ValueError(
            "Bentuk output FNN tidak dikenali. "
            f"Shape output: {output.shape}"
        )

    return np.asarray(
        probabilities,
        dtype=np.float64
    ).reshape(-1)


def get_tabnet_probabilities(
    tabnet_model,
    transformed
):

    output = np.asarray(
        tabnet_model.predict_proba(
            transformed
        )
    )

    if output.ndim != 2:
        raise ValueError(
            "Output probabilitas TabNet tidak berbentuk "
            "matriks dua dimensi."
        )

    classes = getattr(
        tabnet_model,
        "classes_",
        None
    )

    if classes is not None:
        classes = list(classes)

        if 1 not in classes:
            raise ValueError(
                "Kelas target 1 tidak ditemukan pada model TabNet."
            )

        positive_index = classes.index(1)

    else:
        if output.shape[1] != 2:
            raise ValueError(
                "Tidak dapat menentukan indeks kelas positif TabNet."
            )

        positive_index = 1

    return np.asarray(
        output[:, positive_index],
        dtype=np.float64
    ).reshape(-1)


def predict_reservations(
    input_data,
    selected_model,
    metadata,
    preprocessor,
    fnn_model,
    tabnet_model
):

    raw_data = prepare_input_data(
        input_data,
        metadata
    )

    transformed = transform_input(
        raw_data,
        metadata,
        preprocessor
    )

    if selected_model == "FNN":

        probabilities = get_fnn_probabilities(
            fnn_model,
            transformed
        )

    elif selected_model == "TabNet":

        probabilities = get_tabnet_probabilities(
            tabnet_model,
            transformed
        )

    else:
        raise ValueError(
            "Model tidak dikenal. Pilih FNN atau TabNet."
        )

    if len(probabilities) != len(raw_data):
        raise ValueError(
            "Jumlah hasil prediksi tidak sama dengan "
            "jumlah data input."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model menghasilkan probabilitas yang tidak valid."
        )

    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ValueError(
            "Probabilitas model berada di luar rentang 0 sampai 1."
        )

    threshold = metadata["threshold"]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result = raw_data.copy()

    result["model"] = selected_model
    result["probability_canceled"] = probabilities
    result["prediction"] = predictions

    result["prediction_label"] = np.where(
        predictions == 1,
        "Canceled",
        "Not Canceled"
    )

    return result


# ============================================================
# 11. EXPERIMENT FIGURES
# ============================================================

def display_experiment_figures():

    figures = [
        (
            "FNN Training History",
            FIGURE_DIR / "fnn_training_history.png"
        ),
        (
            "ROC and Precision-Recall Comparison",
            FIGURE_DIR / "roc_pr_comparison.png"
        ),
        (
            "Confusion Matrix Comparison",
            FIGURE_DIR / "confusion_matrices.png"
        ),
        (
            "SHAP Summary - FNN",
            FIGURE_DIR / "shap_summary_fnn.png"
        )
    ]

    found = False

    for title, path in figures:

        if not path.exists():
            continue

        found = True

        st.subheader(title)

        st.image(
            str(path),
            use_container_width=True
        )

    if not found:
        st.info(
            "Belum ada visualisasi eksperimen "
            "di folder results/figures."
        )


# ============================================================
# 12. MODEL METRICS DISPLAY
# ============================================================

def display_model_metrics():

    metrics = load_metrics()

    if metrics is None:
        st.warning(
            "File model_comparison_test.csv belum ditemukan "
            "atau tidak memiliki data."
        )
        return

    st.subheader(
        "Performance Comparison"
    )

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    numeric_metrics = metrics.copy()

    # Kolom identitas model tidak perlu dipakai sebagai metrik.
    for column in numeric_metrics.columns:

        numeric_metrics[column] = pd.to_numeric(
            numeric_metrics[column],
            errors="coerce"
        )

    numeric_metrics = (
        numeric_metrics
        .select_dtypes(include="number")
        .dropna(axis=1, how="all")
    )

    if numeric_metrics.empty:
        st.info(
            "Tidak ditemukan kolom metrik numerik "
            "untuk divisualisasikan."
        )
        return

    # Buang baris yang seluruh metriknya kosong.
    numeric_metrics = numeric_metrics.dropna(
        axis=0,
        how="all"
    )

    if numeric_metrics.empty:
        return

    st.subheader(
        "Visual Comparison of Evaluation Metrics"
    )

    st.bar_chart(
        numeric_metrics,
        use_container_width=True
    )


# ============================================================
# 13. SHAP VISUALIZATION
# ============================================================

def display_shap():

    st.subheader(
        "Explainable AI - SHAP"
    )

    st.info(
        "SHAP pada eksperimen ini digunakan untuk menjelaskan "
        "Feedforward Neural Network (FNN). "
        "Hasil SHAP tidak merepresentasikan penjelasan TabNet."
    )

    shap_plot = (
        FIGURE_DIR / "shap_summary_fnn.png"
    )

    if shap_plot.exists():

        st.subheader(
            "SHAP Summary Plot"
        )

        st.image(
            str(shap_plot),
            use_container_width=True
        )

    shap_values_path = (
        SHAP_DIR / "fnn_shap_values.npy"
    )

    feature_names_path = (
        SHAP_DIR / "shap_feature_names.json"
    )

    if not shap_values_path.exists():
        st.warning(
            "fnn_shap_values.npy tidak ditemukan."
        )
        return

    if not feature_names_path.exists():
        st.warning(
            "shap_feature_names.json tidak ditemukan."
        )
        return

    try:

        shap_values = np.load(
            shap_values_path
        )

        with open(
            feature_names_path,
            "r",
            encoding="utf-8"
        ) as file:
            feature_names = json.load(file)

        if not isinstance(feature_names, list):
            raise ValueError(
                "shap_feature_names.json harus berisi list."
            )

        # Normalisasi dimensi SHAP.
        if shap_values.ndim == 3:

            if shap_values.shape[-1] == 1:
                shap_values = shap_values[..., 0]

            else:
                st.warning(
                    "SHAP memiliki beberapa output. "
                    "Format tersebut perlu diperiksa "
                    "sebelum ditampilkan."
                )
                return

        if shap_values.ndim != 2:
            st.warning(
                "Dimensi SHAP tidak sesuai format dua dimensi."
            )
            return

        if shap_values.shape[1] != len(feature_names):
            st.warning(
                "Jumlah fitur SHAP tidak cocok dengan "
                "shap_feature_names.json."
            )
            return

        if not np.isfinite(shap_values).all():
            st.warning(
                "SHAP values mengandung nilai tidak valid."
            )
            return

        importance = np.mean(
            np.abs(shap_values),
            axis=0
        )

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Mean Absolute SHAP": importance
        })

        importance_df = importance_df.sort_values(
            "Mean Absolute SHAP",
            ascending=False
        )

        st.subheader(
            "Feature Importance berdasarkan SHAP"
        )

        st.caption(
            "Nilai yang lebih tinggi menunjukkan kontribusi "
            "absolut rata-rata yang lebih besar terhadap output FNN."
        )

        top_features = importance_df.head(20)

        st.dataframe(
            top_features,
            use_container_width=True,
            hide_index=True
        )

        chart_df = (
            top_features
            .set_index("Feature")
        )

        st.bar_chart(
            chart_df,
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"Gagal membaca artefak SHAP: {error}"
        )


# ============================================================
# 14. SINGLE PREDICTION FORM
# ============================================================

def single_prediction_form(
    metadata,
    reference_data
):

    numeric_columns = metadata[
        "numeric_columns"
    ]

    categorical_columns = metadata[
        "categorical_columns"
    ]

    raw_columns = metadata[
        "raw_feature_columns"
    ]

    input_values = {}

    with st.form(
        "single_prediction_form"
    ):

        st.markdown(
            "### Reservation Information"
        )

        st.caption(
            "Masukkan karakteristik reservasi hotel "
            "untuk memperoleh estimasi kemungkinan pembatalan."
        )

        columns = st.columns(2)

        for index, feature in enumerate(raw_columns):

            with columns[index % 2]:

                if feature in numeric_columns:

                    default_value = 0.0

                    if (
                        not reference_data.empty
                        and feature in reference_data.columns
                    ):

                        numeric_series = pd.to_numeric(
                            reference_data[feature],
                            errors="coerce"
                        ).dropna()

                        if not numeric_series.empty:
                            default_value = float(
                                numeric_series.median()
                            )

                    input_values[feature] = st.number_input(
                        feature,
                        value=default_value,
                        format="%.4f",
                        key=f"single_{feature}"
                    )

                elif feature in categorical_columns:

                    options = []

                    if (
                        not reference_data.empty
                        and feature in reference_data.columns
                    ):

                        options = (
                            reference_data[feature]
                            .dropna()
                            .astype(str)
                            .unique()
                            .tolist()
                        )

                    options = sorted(options)

                    if options:

                        input_values[feature] = st.selectbox(
                            feature,
                            options=options,
                            key=f"single_{feature}"
                        )

                    else:

                        input_values[feature] = st.text_input(
                            feature,
                            key=f"single_{feature}"
                        )

        selected_model = st.selectbox(
            "Prediction Model",
            ["FNN", "TabNet"],
            key="single_prediction_model"
        )

        submitted = st.form_submit_button(
            "Predict Reservation",
            type="primary",
            use_container_width=True
        )

    input_df = pd.DataFrame(
        [input_values],
        columns=raw_columns
    )

    return (
        submitted,
        input_df,
        selected_model
    )


# ============================================================
# 15. LOAD APPLICATION COMPONENTS
# ============================================================

try:

    metadata = load_metadata()

    (
        preprocessor,
        fnn_model,
        tabnet_model
    ) = load_models()

    reference_data = load_reference_data()

except Exception as error:

    st.error(
        "Aplikasi belum dapat memuat model atau artefak."
    )

    st.exception(error)

    st.markdown(
        """
        **Periksa struktur folder repository:**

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
        """
    )

    st.stop()


# ============================================================
# 16. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    "## 🏨 HOTEL ANALYTICS"
)

st.sidebar.caption(
    "FNN | TabNet | Explainable AI"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "MAIN NAVIGATION",
    [
        "Dashboard",
        "Prediksi Reservasi",
        "Prediksi Batch CSV",
        "Perbandingan Model",
        "Explainable AI (SHAP)",
        "Tentang Proyek"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    "### Model Configuration"
)

st.sidebar.write(
    f"Threshold: {metadata['threshold']:.2f}"
)

st.sidebar.write(
    f"Raw Features: {len(metadata['raw_feature_columns'])}"
)

st.sidebar.write(
    "Available Models: FNN and TabNet"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Hotel Booking Cancellation Classification"
)


# ============================================================
# 17. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title(
        "Dashboard Overview"
    )

    st.write(
        "Ringkasan eksperimen klasifikasi "
        "pembatalan reservasi hotel."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Original Dataset",
        f"{metadata.get('dataset_rows_original', 0):,}"
    )

    col2.metric(
        "After Deduplication",
        f"{metadata.get('dataset_rows_after_deduplication', 0):,}"
    )

    col3.metric(
        "Input Features",
        len(metadata["raw_feature_columns"])
    )

    col4.metric(
        "Classification Models",
        "2"
    )

    st.markdown("---")

    display_model_metrics()

    st.markdown("---")

    st.subheader(
        "Experiment Visualizations"
    )

    display_experiment_figures()


# ============================================================
# 18. SINGLE RESERVATION PREDICTION
# ============================================================

elif page == "Prediksi Reservasi":

    st.title(
        "Reservation Prediction"
    )

    st.write(
        "Prediksi kemungkinan pembatalan satu reservasi hotel."
    )

    (
        submitted,
        input_df,
        selected_model
    ) = single_prediction_form(
        metadata,
        reference_data
    )

    if submitted:

        try:

            result = predict_reservations(
                input_df,
                selected_model,
                metadata,
                preprocessor,
                fnn_model,
                tabnet_model
            )

            probability = float(
                result["probability_canceled"].iloc[0]
            )

            prediction = int(
                result["prediction"].iloc[0]
            )

            st.markdown("---")

            st.subheader(
                "Prediction Result"
            )

            if prediction == 1:

                st.error(
                    "⚠️ Prediksi: Reservasi berpotensi dibatalkan."
                )

            else:

                st.success(
                    "✅ Prediksi: Reservasi diperkirakan "
                    "tidak dibatalkan."
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Cancellation Probability",
                f"{probability:.2%}"
            )

            col2.metric(
                "Predicted Class",
                "Canceled (1)"
                if prediction == 1
                else "Not Canceled (0)"
            )

            st.progress(
                float(
                    np.clip(
                        probability,
                        0.0,
                        1.0
                    )
                )
            )

            st.caption(
                f"Model: {selected_model} | "
                f"Decision Threshold: {metadata['threshold']:.2f}"
            )

            with st.expander(
                "View Input Data"
            ):

                st.dataframe(
                    input_df,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                f"Prediksi gagal: {error}"
            )


# ============================================================
# 19. BATCH CSV PREDICTION
# ============================================================

elif page == "Prediksi Batch CSV":

    st.title(
        "Batch Prediction"
    )

    st.write(
        "Unggah file CSV untuk memprediksi "
        "beberapa reservasi sekaligus."
    )

    raw_columns = metadata[
        "raw_feature_columns"
    ]

    if not reference_data.empty:

        template_df = (
            reference_data
            .reindex(columns=raw_columns)
            .head(5)
        )

    else:

        template_df = pd.DataFrame(
            columns=raw_columns
        )

    st.download_button(
        "📥 Download CSV Template",
        data=template_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="batch_prediction_template.csv",
        mime="text/csv"
    )

    selected_model = st.selectbox(
        "Select Prediction Model",
        ["FNN", "TabNet"],
        key="batch_model"
    )

    uploaded_file = st.file_uploader(
        "Upload Reservation CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(
                uploaded_file
            )

            st.subheader(
                "Uploaded Data Preview"
            )

            st.dataframe(
                batch_df.head(10),
                use_container_width=True
            )

            if "is_canceled" in batch_df.columns:

                st.error(
                    "Kolom target is_canceled tidak boleh "
                    "disertakan dalam input prediksi."
                )

            else:

                if st.button(
                    "Run Batch Prediction",
                    type="primary"
                ):

                    with st.spinner(
                        "Memproses prediksi..."
                    ):

                        result = predict_reservations(
                            batch_df,
                            selected_model,
                            metadata,
                            preprocessor,
                            fnn_model,
                            tabnet_model
                        )

                    st.success(
                        f"Prediksi berhasil untuk "
                        f"{len(result):,} reservasi."
                    )

                    st.subheader(
                        "Prediction Results"
                    )

                    st.dataframe(
                        result,
                        use_container_width=True
                    )

                    st.download_button(
                        "📥 Download Prediction Results",
                        data=result.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name=(
                            f"prediction_results_"
                            f"{selected_model.lower()}.csv"
                        ),
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(
                f"Gagal memproses file CSV: {error}"
            )


# ============================================================
# 20. MODEL COMPARISON
# ============================================================

elif page == "Perbandingan Model":

    st.title(
        "Model Performance Comparison"
    )

    st.write(
        "Perbandingan performa Feedforward Neural Network "
        "dan TabNet berdasarkan hasil evaluasi test set."
    )

    display_model_metrics()

    st.markdown("---")

    display_experiment_figures()


# ============================================================
# 21. EXPLAINABLE AI
# ============================================================

elif page == "Explainable AI (SHAP)":

    st.title(
        "Explainable Artificial Intelligence"
    )

    st.write(
        "Interpretasi fitur yang berkontribusi terhadap "
        "prediksi pembatalan reservasi hotel."
    )

    display_shap()


# ============================================================
# 22. ABOUT PROJECT
# ============================================================

elif page == "Tentang Proyek":

    st.title(
        "About This Project"
    )

    st.markdown(
        """
        ### Analisis Perbandingan Feedforward Neural Network
        dan TabNet untuk Klasifikasi Pembatalan Reservasi Hotel
        Menggunakan Explainable AI

        **Dataset**

        Hotel Booking Demand Dataset dari Kaggle.

        **Target Variable**

        `is_canceled`

        - `0`: Not Canceled
        - `1`: Canceled

        **Machine Learning Models**

        1. Feedforward Neural Network (FNN)
        2. TabNet

        **Preprocessing**

        Preprocessing menggunakan pipeline yang telah di-fit
        pada data training. Aplikasi hanya menggunakan
        `preprocessor.transform()` dan tidak melakukan
        fit ulang.

        **Explainable AI**

        SHAP digunakan untuk menjelaskan model FNN.
        Artefak SHAP yang tersedia tidak digunakan untuk
        mengklaim interpretabilitas TabNet.

        **Data Leakage Prevention**

        Fitur `reservation_status` dan
        `reservation_status_date` dikeluarkan dari
        fitur prediksi.
        """
    )

    with st.expander(
        "View Feature Metadata"
    ):

        st.json(metadata)

    if INTEGRATION_PATH.exists():

        with st.expander(
            "View Streamlit Integration Metadata"
        ):

            try:

                with open(
                    INTEGRATION_PATH,
                    "r",
                    encoding="utf-8"
                ) as file:

                    integration_metadata = json.load(file)

                st.json(
                    integration_metadata
                )

            except Exception as error:

                st.warning(
                    "Gagal membaca integration metadata: "
                    f"{error}"
                )


# ============================================================
# 23. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Hotel Cancellation Analytics
        <br>
        Feedforward Neural Network | TabNet | Explainable AI
        <br>
        Final Exam - Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)

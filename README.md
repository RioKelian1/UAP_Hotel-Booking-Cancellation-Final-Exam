# Hotel Booking Cancellation Classification

Aplikasi Streamlit untuk membandingkan prediksi pembatalan reservasi hotel menggunakan Feedforward Neural Network (FNN) dan TabNet, dilengkapi dashboard, prediksi satu data, prediksi batch CSV, perbandingan metrik, dan visualisasi SHAP untuk FNN.

## Struktur folder

```text
project/
├── app.py
├── requirements.txt
├── artifacts/
│   ├── metadata/
│   │   ├── feature_metadata.json
│   │   └── streamlit_integration.json
│   ├── models/
│   │   ├── fnn_model.keras
│   │   └── tabnet_model.zip
│   ├── preprocessors/
│   │   └── preprocessor.joblib
│   └── shap/
│       ├── fnn_shap_values.npy
│       ├── shap_background_raw.csv
│       ├── shap_explain_samples_raw.csv
│       └── shap_feature_names.json
└── results/
    ├── metrics/model_comparison_test.csv
    └── figures/
        ├── fnn_training_history.png
        ├── roc_pr_comparison.png
        ├── confusion_matrices.png
        └── shap_summary_fnn.png
```

## Menjalankan lokal

1. Pastikan semua artefak dari notebook berada pada struktur folder di atas.
2. Buat virtual environment dengan versi Python yang kompatibel dengan TensorFlow dan PyTorch yang dipilih.
3. Instal dependensi: `pip install -r requirements.txt`.
4. Jalankan: `streamlit run app.py`.

## Catatan penting

- Aplikasi menggunakan `raw_feature_columns` dari `feature_metadata.json`.
- Input harus berisi semua fitur mentah dan tidak boleh berisi `is_canceled`.
- Preprocessor yang telah di-fit di notebook digunakan apa adanya; aplikasi tidak melakukan fit ulang.
- Nilai threshold diambil dari metadata.
- SHAP yang tersedia menjelaskan FNN saja, bukan TabNet.
- `requirements.txt` adalah baseline awal. Samakan versi TensorFlow, PyTorch, NumPy, scikit-learn, dan Python dengan lingkungan notebook yang benar-benar digunakan sebelum deployment. Jangan mengubah versi scikit-learn setelah menyimpan `joblib` tanpa menguji ulang pemuatan preprocessor.

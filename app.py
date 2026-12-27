
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path

# ==================================================
# 1. KONFIGURASI
# ==================================================

st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "Dataset" / "airline_passenger_satisfaction" / "train.csv"
TEST_PATH = BASE_DIR / "Dataset" / "airline_passenger_satisfaction" / "test.csv"
PREPROCESSOR_PATH = BASE_DIR / "preprocessor.pkl"
MLP_PATH = BASE_DIR / "models" / "mlp_model.keras"
XGB_PATH = BASE_DIR / "models" / "xgb_model.pkl"

# ==================================================
# 2. HASIL EVALUASI TRAINING TERBARU
# ==================================================

evaluation_results = pd.DataFrame({
    "Model": ["MLP", "XGBoost"],
    "Accuracy": [0.9613104404, 0.9633892824],
    "Precision": [0.9734110362, 0.9730267922],
    "Recall": [0.9374725949, 0.9427343681],
    "F1-Score": [0.9551038642, 0.9576410850],
    "Training Time": [16.909369, 1.914953]
})

confusion_matrices = {
    "MLP": pd.DataFrame(
        [[14281, 292], [713, 10690]],
        index=["Neutral/Dissatisfied", "Satisfied"],
        columns=["Prediksi Neutral/Dissatisfied", "Prediksi Satisfied"]
    ),
    "XGBoost": pd.DataFrame(
        [[14275, 298], [653, 10750]],
        index=["Neutral/Dissatisfied", "Satisfied"],
        columns=["Prediksi Neutral/Dissatisfied", "Prediksi Satisfied"]
    )
}

# ==================================================
# 3. TAMPILAN
# ==================================================

st.markdown("""
<style>
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(120,130,145,0.2);
}
[data-testid="stMetric"] {
    background: var(--secondary-background-color);
    border: 1px solid rgba(120,130,145,0.2);
    border-radius: 8px;
    padding: 14px 16px;
}
.subtle-text {
    opacity: 0.72;
    font-size: 0.94rem;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# 4. MEMUAT DATASET
# ==================================================

@st.cache_data
def load_dataset():
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        return None, None

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    return train, test


# ==================================================
# 5. MEMUAT MODEL
# ==================================================

@st.cache_resource
def load_models():
    required_files = [
        PREPROCESSOR_PATH,
        MLP_PATH,
        XGB_PATH
    ]

    missing = [
        str(file.relative_to(BASE_DIR))
        for file in required_files
        if not file.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "File tidak ditemukan: " + ", ".join(missing)
        )

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    mlp_model = tf.keras.models.load_model(MLP_PATH)
    xgb_model = joblib.load(XGB_PATH)

    return preprocessor, mlp_model, xgb_model


train_df, test_df = load_dataset()

try:
    preprocessor, mlp_model, xgb_model = load_models()
    model_error = None

except Exception as error:
    preprocessor = None
    mlp_model = None
    xgb_model = None
    model_error = str(error)


# ==================================================
# 6. FUNGSI BANTU
# ==================================================

def page_header(title, description):
    st.title(title)
    st.markdown(
        f'<p class="subtle-text">{description}</p>',
        unsafe_allow_html=True
    )
    st.divider()


def check_models():
    if model_error:
        st.error("Model belum dapat dimuat.")
        st.code(model_error)
        return False

    return True


def predict_passenger(data, model_name):
    transformed = preprocessor.transform(data)

    if model_name == "MLP":
        probability = float(
            mlp_model.predict(
                transformed,
                verbose=0
            ).reshape(-1)[0]
        )
    else:
        probability = float(
            xgb_model.predict_proba(transformed)[0][1]
        )

    prediction = 1 if probability >= 0.5 else 0

    return prediction, probability


# ==================================================
# 7. SIDEBAR
# ==================================================

with st.sidebar:
    st.markdown("## Airline Satisfaction")
    st.caption("Sistem analisis kepuasan penumpang")

    st.divider()

    page = st.radio(
        "Menu Navigasi",
        [
            "Dashboard",
            "Prediksi",
            "Evaluasi Model",
            "Tentang"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("Proyek UAP")
    st.caption("Praktikum Pembelajaran Mesin")


# ==================================================
# 8. HALAMAN DASHBOARD
# ==================================================

if page == "Dashboard":

    page_header(
        "Dashboard",
        "Ringkasan dataset dan hasil pengembangan model prediksi kepuasan penumpang."
    )

    if train_df is None or test_df is None:
        st.warning(
            "Dataset tidak ditemukan. Periksa folder Dataset."
        )

    else:
        total_data = len(train_df) + len(test_df)

        feature_columns = [
            column for column in train_df.columns
            if column not in [
                "Unnamed: 0",
                "id",
                "satisfaction"
            ]
        ]

        target_counts = train_df["satisfaction"].value_counts()

        satisfied = int(
            target_counts.get("satisfied", 0)
        )

        dissatisfied = int(
            target_counts.get("neutral or dissatisfied", 0)
        )

        st.subheader("Ringkasan Dataset")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Data", f"{total_data:,}")
        col2.metric("Jumlah Atribut", len(feature_columns))
        col3.metric("Data Latih", f"{len(train_df):,}")
        col4.metric("Data Uji", f"{len(test_df):,}")

        st.divider()

        st.subheader("Distribusi Tingkat Kepuasan")

        left, right = st.columns([1.2, 1])

        with left:
            distribution = pd.DataFrame({
                "Kategori": [
                    "Satisfied",
                    "Neutral or Dissatisfied"
                ],
                "Jumlah": [
                    satisfied,
                    dissatisfied
                ]
            }).set_index("Kategori")

            st.bar_chart(
                distribution,
                color="#315A7D"
            )

        with right:
            st.markdown("**Informasi Dataset**")

            st.write(f"- Data latih: **{len(train_df):,} baris**")
            st.write(f"- Data uji: **{len(test_df):,} baris**")
            st.write(f"- Total data: **{total_data:,} baris**")
            st.write(f"- Atribut prediksi: **{len(feature_columns)}**")
            st.write("- Target: **satisfaction**")
            st.write("- Sumber: **Kaggle**")

        st.divider()

        st.subheader("Ringkasan Performa Model")

        mlp_accuracy = evaluation_results.loc[
            evaluation_results["Model"] == "MLP", "Accuracy"
        ].iloc[0]

        xgb_accuracy = evaluation_results.loc[
            evaluation_results["Model"] == "XGBoost", "Accuracy"
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Akurasi MLP",
            f"{mlp_accuracy:.2%}"
        )

        c2.metric(
            "Akurasi XGBoost",
            f"{xgb_accuracy:.2%}",
            delta=f"{(xgb_accuracy - mlp_accuracy) * 100:.2f} poin persentase"
        )

        c3.metric(
            "Akurasi Tertinggi",
            "XGBoost"
        )

        st.dataframe(
            evaluation_results.drop(columns=["Training Time"]).style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-Score": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# 9. HALAMAN PREDIKSI
# ==================================================

elif page == "Prediksi":

    page_header(
        "Prediksi Kepuasan Penumpang",
        "Masukkan karakteristik penumpang dan penilaian layanan penerbangan."
    )

    if not check_models():
        st.stop()

    with st.form("prediction_form"):

        st.subheader("1. Informasi Penumpang")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Jenis Kelamin",
                ["Male", "Female"]
            )

            customer_type = st.selectbox(
                "Tipe Pelanggan",
                ["Loyal Customer", "disloyal Customer"]
            )

        with col2:
            age = st.number_input(
                "Usia",
                min_value=7,
                max_value=100,
                value=30
            )

            travel_type = st.selectbox(
                "Jenis Perjalanan",
                ["Business travel", "Personal Travel"]
            )

        with col3:
            travel_class = st.selectbox(
                "Kelas Penerbangan",
                ["Business", "Eco", "Eco Plus"]
            )

            flight_distance = st.number_input(
                "Jarak Penerbangan",
                min_value=0,
                max_value=10000,
                value=1000
            )

        st.divider()

        st.subheader("2. Penilaian Layanan")

        st.caption(
            "Berikan penilaian layanan pada skala 0 sampai 5."
        )

        service_fields = [
            ("Inflight wifi service", "Layanan Wi-Fi"),
            ("Departure/Arrival time convenient", "Kesesuaian waktu penerbangan"),
            ("Ease of Online booking", "Kemudahan pemesanan online"),
            ("Gate location", "Lokasi gerbang"),
            ("Food and drink", "Makanan dan minuman"),
            ("Online boarding", "Boarding online"),
            ("Seat comfort", "Kenyamanan kursi"),
            ("Inflight entertainment", "Hiburan dalam pesawat"),
            ("On-board service", "Pelayanan di pesawat"),
            ("Leg room service", "Ruang kaki"),
            ("Baggage handling", "Penanganan bagasi"),
            ("Checkin service", "Layanan check-in"),
            ("Inflight service", "Layanan selama penerbangan"),
            ("Cleanliness", "Kebersihan")
        ]

        ratings = {}

        rating_col1, rating_col2 = st.columns(2)

        for index, (column_name, label) in enumerate(service_fields):

            target_col = (
                rating_col1 if index % 2 == 0
                else rating_col2
            )

            with target_col:
                ratings[column_name] = st.slider(
                    label,
                    min_value=0,
                    max_value=5,
                    value=3,
                    key=f"rating_{index}"
                )

        st.divider()

        st.subheader("3. Informasi Keterlambatan")

        delay_col1, delay_col2 = st.columns(2)

        with delay_col1:
            departure_delay = st.number_input(
                "Keterlambatan Keberangkatan (menit)",
                min_value=0,
                max_value=10000,
                value=0
            )

        with delay_col2:
            arrival_delay = st.number_input(
                "Keterlambatan Kedatangan (menit)",
                min_value=0,
                max_value=10000,
                value=0
            )

        st.divider()

        st.subheader("4. Model Klasifikasi")

        selected_model = st.selectbox(
            "Pilih Model",
            ["XGBoost", "MLP"]
        )

        submitted = st.form_submit_button(
            "Proses Prediksi",
            type="primary",
            use_container_width=True
        )

    if submitted:

        input_values = {
            "Gender": gender,
            "Customer Type": customer_type,
            "Age": age,
            "Type of Travel": travel_type,
            "Class": travel_class,
            "Flight Distance": flight_distance,
            **ratings,
            "Departure Delay in Minutes": departure_delay,
            "Arrival Delay in Minutes": arrival_delay
        }

        input_df = pd.DataFrame([input_values])

        try:
            prediction, probability = predict_passenger(
                input_df,
                selected_model
            )

            st.divider()
            st.subheader("Hasil Prediksi")

            result_col, probability_col = st.columns(2)

            with result_col:
                st.markdown("**Kategori Kepuasan**")

                if prediction == 1:
                    st.success("SATISFIED")
                    st.write(
                        "Penumpang diprediksi merasa puas."
                    )
                else:
                    st.warning("NEUTRAL OR DISSATISFIED")
                    st.write(
                        "Penumpang diprediksi netral atau tidak puas."
                    )

            with probability_col:
                st.markdown("**Probabilitas Kelas Satisfied**")

                st.metric(
                    "Probabilitas",
                    f"{probability:.2%}"
                )

                st.progress(
                    float(np.clip(probability, 0, 1))
                )

            st.divider()

            st.markdown("**Rincian Probabilitas Prediksi**")

            probability_data = pd.DataFrame({
                "Kategori": [
                    "Neutral or Dissatisfied",
                    "Satisfied"
                ],
                "Probabilitas (%)": [
                    (1 - probability) * 100,
                    probability * 100
                ]
            })

            st.bar_chart(
                probability_data,
                x="Kategori",
                y="Probabilitas (%)",
                horizontal=True,
                color="#315A7D"
            )

            st.caption(
                "Grafik menunjukkan persentase probabilitas "
                "untuk masing-masing kategori kepuasan."
            )

            st.caption(
                f"Model yang digunakan: {selected_model}. "
                "Hasil merupakan estimasi berdasarkan data masukan."
            )

        except Exception as error:
            st.error("Prediksi tidak berhasil diproses.")
            st.code(str(error))

            st.info(
                "Periksa kesesuaian nama kolom input dengan "
                "kolom yang digunakan saat preprocessing."
            )


# ==================================================
# 10. HALAMAN EVALUASI MODEL
# ==================================================

elif page == "Evaluasi Model":

    page_header(
        "Evaluasi Model",
        "Perbandingan performa MLP dan XGBoost berdasarkan hasil pengujian."
    )

    st.subheader("Perbandingan Metrik Evaluasi")

    selected_metric = st.selectbox(
        "Pilih Metrik Evaluasi",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ]
    )

    chart_data = evaluation_results[
        ["Model", selected_metric]
    ].set_index("Model")

    st.bar_chart(
        chart_data,
        color="#315A7D"
    )

    st.divider()

    st.subheader("Tabel Hasil Evaluasi")

    st.dataframe(
        evaluation_results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "Training Time": "{:.2f} detik"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Confusion Matrix")

    st.caption(
        "Confusion matrix menunjukkan perbandingan antara "
        "kelas aktual dan kelas hasil prediksi pada data uji."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Multilayer Perceptron (MLP)**")
        st.dataframe(
            confusion_matrices["MLP"],
            use_container_width=True
        )

    with col2:
        st.markdown("**XGBoost**")
        st.dataframe(
            confusion_matrices["XGBoost"],
            use_container_width=True
        )

    st.divider()

    st.subheader("Penjelasan Metrik")

    st.markdown("""
    - **Accuracy:** Proporsi seluruh prediksi yang benar.
    - **Precision:** Ketepatan model dalam memprediksi kelas positif.
    - **Recall:** Kemampuan model menemukan data kelas positif.
    - **F1-Score:** Keseimbangan antara precision dan recall.
    - **Confusion Matrix:** Tabel yang memperlihatkan jumlah prediksi benar dan salah pada setiap kelas.
    """)

    st.divider()

    st.subheader("Kesimpulan Evaluasi")

    st.write(
        "Berdasarkan hasil pengujian pada data uji, "
        "XGBoost memperoleh accuracy sebesar 96,34%, "
        "sedangkan MLP memperoleh accuracy sebesar 96,13%."
    )

    st.write(
        "XGBoost juga memperoleh nilai recall dan F1-Score "
        "yang sedikit lebih tinggi. Sementara itu, MLP memiliki "
        "nilai precision sedikit lebih tinggi."
    )

    st.info(
        "Berdasarkan hasil eksperimen ini, XGBoost memiliki "
        "performa keseluruhan yang sedikit lebih baik."
    )


# ==================================================
# 11. HALAMAN TENTANG
# ==================================================

elif page == "Tentang":

    page_header(
        "Tentang Penelitian",
        "Informasi mengenai sistem dan metode yang digunakan."
    )

    st.subheader(
        "Klasifikasi Tingkat Kepuasan Penumpang Pesawat"
    )

    st.write(
        "Penelitian ini mengembangkan sistem klasifikasi untuk "
        "memperkirakan tingkat kepuasan penumpang pesawat berdasarkan "
        "karakteristik penumpang, jenis perjalanan, kelas penerbangan, "
        "penilaian layanan, serta informasi keterlambatan penerbangan."
    )

    st.divider()

    st.subheader("Metode yang Digunakan")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Multilayer Perceptron (MLP)**")

        st.write(
            "MLP merupakan jaringan saraf tiruan yang mempelajari "
            "pola hubungan antara atribut masukan dan kategori kepuasan."
        )

    with col2:
        st.markdown("**Extreme Gradient Boosting (XGBoost)**")

        st.write(
            "XGBoost merupakan metode ensemble berbasis boosting "
            "yang membangun model secara bertahap untuk meningkatkan "
            "kemampuan prediksi."
        )

    st.divider()

    st.subheader("Informasi Dataset")

    st.write(
        "Dataset yang digunakan adalah Airline Passenger Satisfaction, "
        "yang berisi informasi penumpang dan penilaian terhadap "
        "layanan penerbangan."
    )

    st.markdown(
        "[Sumber Dataset – Kaggle](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)"
    )

    st.caption(
        "Aplikasi ini dibuat untuk keperluan praktikum Pembelajaran Mesin."
    )


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.caption(
    "Airline Passenger Satisfaction | Sistem Klasifikasi Machine Learning"
)


import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path

# =========================================================
# 1. KONFIGURASI
# =========================================================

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


# =========================================================
# 2. HASIL EVALUASI MODEL
# =========================================================

evaluation_results = pd.DataFrame({
    "Model": ["MLP", "XGBoost"],
    "Accuracy": [0.9613104404, 0.9633892824],
    "Precision": [0.9734110362, 0.9730267922],
    "Recall": [0.9374725949, 0.9427343681],
    "F1-Score": [0.9551038642, 0.9576410850],
    "Training Time (s)": [16.909369, 1.914953]
})

confusion_matrices = {
    "MLP": np.array([
        [14281, 292],
        [713, 10690]
    ]),
    "XGBoost": np.array([
        [14275, 298],
        [653, 10750]
    ])
}


# =========================================================
# 3. CSS GLOBAL
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0A0B0D;
    color: #F5F5F5;
}

[data-testid="stHeader"] {
    background: #0A0B0D;
}

[data-testid="stSidebar"] {
    background: #111316;
    border-right: 1px solid #292D33;
}

[data-testid="stSidebar"] * {
    color: #E5E7EB;
}

.block-container {
    max-width: 1320px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F5F5F5;
    font-weight: 500;
}

p, label {
    color: #A8ADB5;
}

[data-testid="stMetric"] {
    background: #15181C;
    border: 1px solid #292D33;
    border-radius: 4px;
    padding: 19px;
}

[data-testid="stMetricLabel"] {
    color: #9BA2AC;
    font-size: 13px;
}

[data-testid="stMetricValue"] {
    color: #F4F5F6;
    font-size: 27px;
    font-weight: 600;
}

div[data-testid="stForm"] {
    background: #131619;
    border: 1px solid #292D33;
    border-radius: 4px;
    padding: 22px;
}

.stTextInput input,
.stNumberInput input {
    background: #191D21;
    color: white;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #191D21;
    border-color: #343941;
    color: white;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #DDE5ED;
    color: #101419;
    border: 1px solid #DDE5ED;
    border-radius: 3px;
    padding: 9px 22px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #FFFFFF;
    border-color: white;
    color: #101419;
}

[data-testid="stDataFrame"] {
    border: 1px solid #292D33;
    border-radius: 4px;
}

hr {
    border-color: #292D33;
}

[data-testid="stProgressBar"] > div > div {
    background: #91AFC9;
}

.stRadio label {
    color: #D4D8DE !important;
}

.section-heading {
    color: #E7EBEF;
    font-size: 17px;
    font-weight: 500;
    margin-top: 32px;
    margin-bottom: 16px;
}

.page-heading {
    color: #F5F5F5;
    font-size: 29px;
    font-weight: 500;
    margin-bottom: 8px;
}

.page-description {
    color: #939BA5;
    font-size: 13px;
    line-height: 1.8;
    margin-bottom: 28px;
}

.simple-card {
    background: #15181C;
    border: 1px solid #292D33;
    padding: 20px;
    border-radius: 3px;
    margin-bottom: 12px;
}

.simple-card-title {
    color: #DDE5ED;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 9px;
}

.simple-card-text {
    color: #969EA8;
    font-size: 12px;
    line-height: 1.8;
}

.chart-row {
    margin-bottom: 23px;
}

.chart-label {
    display: flex;
    justify-content: space-between;
    color: #B9C0C9;
    font-size: 12px;
    margin-bottom: 9px;
}

.chart-track {
    height: 7px;
    width: 100%;
    background: #292E34;
    overflow: hidden;
}

.chart-fill {
    height: 7px;
    background: #8EA9C1;
}

.result-box {
    background: #15191D;
    border: 1px solid #343A42;
    border-left: 3px solid #91AFC9;
    padding: 22px;
    margin-top: 20px;
}

.result-heading {
    color: #939DA8;
    font-size: 12px;
    letter-spacing: 1px;
    margin-bottom: 12px;
}

.result-number {
    color: #E8EDF2;
    font-size: 32px;
    font-weight: 500;
}

.footer {
    border-top: 1px solid #292D33;
    margin-top: 55px;
    padding-top: 20px;
    text-align: center;
    color: #737B85;
    font-size: 11px;
}

.sidebar-title {
    font-size: 17px;
    color: #FFFFFF;
    font-weight: 600;
    letter-spacing: 1px;
}

.sidebar-subtitle {
    font-size: 11px;
    color: #828B96;
    line-height: 1.7;
    margin-top: 7px;
}

[data-testid="stAlert"] {
    background: #171C21;
    border-color: #414B56;
    color: #E4E9EF;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HELPER TAMPILAN
# =========================================================

def page_header(title, description):
    st.markdown(
        f'<div class="page-heading">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="page-description">{description}</div>',
        unsafe_allow_html=True
    )


def section_title(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def simple_card(title, description):
    st.markdown(f"""
        <div class="simple-card">
            <div class="simple-card-title">{title}</div>
            <div class="simple-card-text">{description}</div>
        </div>
    """, unsafe_allow_html=True)


def horizontal_bar(label, value, percentage, color="#8EA9C1"):
    percentage = max(0, min(float(percentage), 100))

    st.markdown(f"""
        <div class="chart-row">
            <div class="chart-label">
                <span>{label}</span>
                <span>{value}</span>
            </div>
            <div class="chart-track">
                <div class="chart-fill"
                     style="width:{percentage}%; background:{color};">
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)


# =========================================================
# 5. LOAD DATASET
# =========================================================

@st.cache_data
def load_dataset():
    try:
        train = pd.read_csv(TRAIN_PATH)
        test = pd.read_csv(TEST_PATH)
        return train, test

    except Exception:
        return None, None


# =========================================================
# 6. LOAD MODEL
# =========================================================

@st.cache_resource
def load_models():
    try:
        if not PREPROCESSOR_PATH.exists():
            return None, None, None

        if not MLP_PATH.exists() or not XGB_PATH.exists():
            return None, None, None

        preprocessor = joblib.load(PREPROCESSOR_PATH)

        mlp_model = tf.keras.models.load_model(
            MLP_PATH
        )

        xgb_model = joblib.load(XGB_PATH)

        return preprocessor, mlp_model, xgb_model

    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None, None, None


train_data, test_data = load_dataset()

preprocessor, mlp_model, xgb_model = load_models()


# =========================================================
# 7. FUNGSI PREDIKSI
# =========================================================

def predict_passenger(data, model_name):

    input_df = pd.DataFrame([data])

    transformed_data = preprocessor.transform(input_df)

    if model_name == "MLP":

        probability = float(
            mlp_model.predict(
                transformed_data,
                verbose=0
            ).reshape(-1)[0]
        )

    else:

        probability = float(
            xgb_model.predict_proba(
                transformed_data
            )[0][1]
        )

    prediction = 1 if probability >= 0.5 else 0

    return prediction, probability


# =========================================================
# 8. NAVIGASI DAN CALLBACK
# =========================================================

def go_to_dashboard():
    st.session_state.menu = "Dashboard"


if "menu" not in st.session_state:
    st.session_state.menu = "Beranda"


# =========================================================
# 9. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">AIRLINE PROJECT</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-subtitle">'
        'Passenger Satisfaction Classification'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    menu = st.radio(
        "NAVIGASI",
        [
            "Beranda",
            "Dashboard",
            "Prediksi",
            "Evaluasi Model",
            "Tentang"
        ],
        key="menu"
    )

    st.divider()

    st.caption("UAP MACHINE LEARNING")
    st.caption("Multilayer Perceptron & XGBoost")


# =========================================================
# 10. BERANDA
# =========================================================

if menu == "Beranda":

    components.html("""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">

    <style>
        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            background: transparent;
            font-family: Arial, sans-serif;
        }

        .hero {
            height: 510px;
            background:
                radial-gradient(
                    ellipse at 75% 20%,
                    #343A40 0%,
                    transparent 35%
                ),
                radial-gradient(
                    ellipse at 15% 85%,
                    #20262C 0%,
                    transparent 40%
                ),
                linear-gradient(
                    135deg,
                    #181B1F,
                    #08090B 70%
                );

            border: 1px solid #282D33;

            display: flex;
            justify-content: center;
            align-items: center;
            text-align: center;

            padding: 40px 25px;

            position: relative;
            overflow: hidden;
        }

        .hero-content {
            position: relative;
            z-index: 2;
            max-width: 850px;
        }

        .hero-small {
            color: #AAB5C0;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 5px;
            margin-bottom: 30px;
        }

        .hero-title {
            color: #FFFFFF;
            font-size: 55px;
            font-weight: 400;
            line-height: 1.15;
            letter-spacing: -2px;
            margin-bottom: 22px;
        }

        .hero-description {
            color: #A7ADB5;
            font-size: 14px;
            line-height: 1.9;
            max-width: 700px;
            margin: auto;
        }

        .hero-note {
            color: #87919C;
            font-size: 10px;
            letter-spacing: 3px;
            margin-top: 55px;
        }

        .shape {
            position: absolute;
            width: 300px;
            height: 550px;
            background: linear-gradient(145deg, #41464D, #171A1E);
            opacity: 0.22;
            transform: rotate(28deg);
            left: -170px;
            top: 100px;
        }

        .shape2 {
            position: absolute;
            width: 300px;
            height: 450px;
            background: #555B62;
            opacity: 0.13;
            transform: rotate(-35deg);
            right: -130px;
            bottom: -250px;
        }

        @media(max-width: 700px) {
            .hero-title {
                font-size: 36px;
            }

            .hero-description {
                font-size: 12px;
            }

            .hero-note {
                font-size: 8px;
                letter-spacing: 1px;
            }
        }
    </style>
    </head>

    <body>

        <div class="hero">

            <div class="shape"></div>
            <div class="shape2"></div>

            <div class="hero-content">

                <div class="hero-small">
                    MACHINE LEARNING PROJECT
                </div>

                <div class="hero-title">
                    Airline Passenger<br>
                    Satisfaction
                </div>

                <div class="hero-description">
                    Sistem klasifikasi tingkat kepuasan penumpang
                    pesawat menggunakan Multilayer Perceptron
                    dan XGBoost. Analisis data dan hasil prediksi
                    dalam satu aplikasi.
                </div>

                <div class="hero-note">
                    DATA ANALYSIS &nbsp; / &nbsp;
                    CLASSIFICATION &nbsp; / &nbsp;
                    PREDICTION
                </div>

            </div>
        </div>

    </body>
    </html>
    """, height=530, scrolling=False)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])

    with col2:
        st.button(
            "Mulai Analisis",
            use_container_width=True,
            on_click=go_to_dashboard
        )

    section_title("Tentang Sistem")

    col1, col2, col3 = st.columns(3)

    with col1:
        simple_card(
            "01 — Dashboard",
            "Menampilkan informasi dataset, distribusi kepuasan "
            "penumpang, dan ringkasan hasil penelitian."
        )

    with col2:
        simple_card(
            "02 — Prediksi",
            "Melakukan klasifikasi tingkat kepuasan penumpang "
            "menggunakan model MLP atau XGBoost."
        )

    with col3:
        simple_card(
            "03 — Evaluasi",
            "Membandingkan performa kedua model berdasarkan "
            "Accuracy, Precision, Recall, dan F1-Score."
        )


# =========================================================
# 11. DASHBOARD
# =========================================================

elif menu == "Dashboard":

    page_header(
        "Dashboard",
        "Ringkasan dataset dan hasil klasifikasi tingkat "
        "kepuasan penumpang pesawat."
    )

    if train_data is None or test_data is None:

        st.error(
            "Dataset tidak ditemukan. Periksa lokasi file dataset."
        )

    else:

        total_data = len(train_data) + len(test_data)

        total_features = len(
            train_data.drop(
                columns=[
                    "Unnamed: 0",
                    "id",
                    "satisfaction"
                ],
                errors="ignore"
            ).columns
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Dataset", f"{total_data:,}")
        c2.metric("Jumlah Atribut", total_features)
        c3.metric("Data Training", f"{len(train_data):,}")
        c4.metric("Data Testing", f"{len(test_data):,}")

        section_title("Distribusi Tingkat Kepuasan")

        satisfied = (
            train_data["satisfaction"] == "satisfied"
        ).sum()

        dissatisfied = (
            train_data["satisfaction"] ==
            "neutral or dissatisfied"
        ).sum()

        total = len(train_data)

        col1, col2 = st.columns([1.5, 1])

        with col1:

            horizontal_bar(
                "Satisfied",
                f"{satisfied:,} data",
                satisfied / total * 100
            )

            horizontal_bar(
                "Neutral / Dissatisfied",
                f"{dissatisfied:,} data",
                dissatisfied / total * 100,
                "#68737F"
            )

        with col2:

            st.metric(
                "Satisfied",
                f"{satisfied:,}",
                f"{satisfied / total * 100:.2f}%"
            )

            st.metric(
                "Neutral / Dissatisfied",
                f"{dissatisfied:,}",
                f"{dissatisfied / total * 100:.2f}%"
            )

        section_title("Informasi Dataset")

        col1, col2 = st.columns(2)

        with col1:
            simple_card(
                "Sumber Dataset",
                "Airline Passenger Satisfaction Dataset yang "
                "diperoleh dari Kaggle. Dataset berisi informasi "
                "penumpang, karakteristik perjalanan, dan penilaian "
                "layanan pesawat."
            )

        with col2:
            simple_card(
                "Tujuan Penelitian",
                "Membangun model klasifikasi untuk memprediksi "
                "tingkat kepuasan penumpang berdasarkan karakteristik "
                "dan pengalaman layanan penerbangan."
            )

        section_title("Hasil Evaluasi Model")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Akurasi MLP",
                f"{evaluation_results.iloc[0]['Accuracy'] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Akurasi XGBoost",
                f"{evaluation_results.iloc[1]['Accuracy'] * 100:.2f}%"
            )

        st.dataframe(
            evaluation_results.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-Score": "{:.2%}",
                "Training Time (s)": "{:.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 12. PREDIKSI
# =========================================================

elif menu == "Prediksi":

    page_header(
        "Prediksi Kepuasan Penumpang",
        "Masukkan informasi penumpang dan penilaian layanan "
        "untuk melakukan klasifikasi menggunakan model Machine Learning."
    )

    if preprocessor is None:

        st.error(
            "Model belum tersedia. Pastikan preprocessing dan "
            "training sudah dijalankan."
        )

    else:

        with st.form("prediction_form"):

            section_title("Informasi Penumpang")

            c1, c2, c3 = st.columns(3)

            with c1:
                gender = st.selectbox(
                    "Gender",
                    ["Male", "Female"]
                )

            with c2:
                customer_type = st.selectbox(
                    "Customer Type",
                    [
                        "Loyal Customer",
                        "disloyal Customer"
                    ]
                )

            with c3:
                age = st.number_input(
                    "Age",
                    min_value=7,
                    max_value=100,
                    value=30
                )

            c1, c2, c3 = st.columns(3)

            with c1:
                travel_type = st.selectbox(
                    "Type of Travel",
                    [
                        "Business travel",
                        "Personal Travel"
                    ]
                )

            with c2:
                travel_class = st.selectbox(
                    "Class",
                    [
                        "Business",
                        "Eco",
                        "Eco Plus"
                    ]
                )

            with c3:
                flight_distance = st.number_input(
                    "Flight Distance",
                    min_value=0,
                    max_value=10000,
                    value=1000
                )

            section_title("Penilaian Layanan")

            c1, c2, c3 = st.columns(3)

            with c1:

                wifi = st.slider("Inflight wifi service", 0, 5, 3)

                departure_convenient = st.slider(
                    "Departure/Arrival time convenient",
                    0, 5, 3
                )

                online_booking = st.slider(
                    "Ease of Online booking",
                    0, 5, 3
                )

                gate = st.slider("Gate location", 0, 5, 3)

                food = st.slider("Food and drink", 0, 5, 3)

                boarding = st.slider("Online boarding", 0, 5, 3)

            with c2:

                seat = st.slider("Seat comfort", 0, 5, 3)

                entertainment = st.slider(
                    "Inflight entertainment",
                    0, 5, 3
                )

                onboard = st.slider(
                    "On-board service",
                    0, 5, 3
                )

                legroom = st.slider(
                    "Leg room service",
                    0, 5, 3
                )

                baggage = st.slider(
                    "Baggage handling",
                    0, 5, 3
                )

                checkin = st.slider(
                    "Checkin service",
                    0, 5, 3
                )

            with c3:

                inflight = st.slider(
                    "Inflight service",
                    0, 5, 3
                )

                cleanliness = st.slider(
                    "Cleanliness",
                    0, 5, 3
                )

                departure_delay = st.number_input(
                    "Departure Delay (Minutes)",
                    min_value=0,
                    max_value=10000,
                    value=0
                )

                arrival_delay = st.number_input(
                    "Arrival Delay (Minutes)",
                    min_value=0,
                    max_value=10000,
                    value=0
                )

            section_title("Model Klasifikasi")

            model_choice = st.selectbox(
                "Pilih Model",
                ["XGBoost", "MLP"]
            )

            submitted = st.form_submit_button(
                "Proses Prediksi",
                use_container_width=True
            )

        if submitted:

            input_data = {
                "Gender": gender,
                "Customer Type": customer_type,
                "Age": age,
                "Type of Travel": travel_type,
                "Class": travel_class,
                "Flight Distance": flight_distance,
                "Inflight wifi service": wifi,
                "Departure/Arrival time convenient": departure_convenient,
                "Ease of Online booking": online_booking,
                "Gate location": gate,
                "Food and drink": food,
                "Online boarding": boarding,
                "Seat comfort": seat,
                "Inflight entertainment": entertainment,
                "On-board service": onboard,
                "Leg room service": legroom,
                "Baggage handling": baggage,
                "Checkin service": checkin,
                "Inflight service": inflight,
                "Cleanliness": cleanliness,
                "Departure Delay in Minutes": departure_delay,
                "Arrival Delay in Minutes": arrival_delay
            }

            try:

                prediction, probability = predict_passenger(
                    input_data,
                    model_choice
                )

                st.markdown("""
                    <div class="result-box">
                        <div class="result-heading">
                            HASIL PREDIKSI
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                if prediction == 1:
                    st.success("Prediksi: Satisfied (Puas)")
                else:
                    st.warning(
                        "Prediksi: Neutral / Dissatisfied "
                        "(Netral / Tidak Puas)"
                    )

                st.markdown(
                    f'<div class="result-number">'
                    f'{probability * 100:.2f}%'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "Probabilitas untuk kategori Satisfied"
                )

                st.progress(
                    float(np.clip(probability, 0, 1))
                )

                section_title("Probabilitas Prediksi")

                horizontal_bar(
                    "Satisfied",
                    f"{probability * 100:.2f}%",
                    probability * 100
                )

                horizontal_bar(
                    "Neutral / Dissatisfied",
                    f"{(1 - probability) * 100:.2f}%",
                    (1 - probability) * 100,
                    "#68737F"
                )

                st.caption(
                    f"Model yang digunakan: {model_choice}"
                )

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat prediksi: {e}"
                )


# =========================================================
# 13. EVALUASI MODEL
# =========================================================

elif menu == "Evaluasi Model":

    page_header(
        "Evaluasi Model",
        "Perbandingan performa model MLP dan XGBoost "
        "berdasarkan hasil pengujian."
    )

    selected_metric = st.selectbox(
        "Pilih Metrik Evaluasi",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ]
    )

    section_title(
        f"Perbandingan {selected_metric}"
    )

    for _, row in evaluation_results.iterrows():

        horizontal_bar(
            row["Model"],
            f"{row[selected_metric] * 100:.2f}%",
            row[selected_metric] * 100
        )

    section_title("Tabel Hasil Evaluasi")

    st.dataframe(
        evaluation_results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "Training Time (s)": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    section_title("Confusion Matrix")

    selected_model = st.selectbox(
        "Pilih Model",
        ["MLP", "XGBoost"]
    )

    cm = confusion_matrices[selected_model]

    cm_df = pd.DataFrame(
        cm,
        index=[
            "Aktual: Neutral / Dissatisfied",
            "Aktual: Satisfied"
        ],
        columns=[
            "Prediksi: Neutral / Dissatisfied",
            "Prediksi: Satisfied"
        ]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    st.caption(
        "Baris menunjukkan kelas aktual dan kolom menunjukkan "
        "kelas prediksi."
    )

    section_title("Penjelasan Metrik")

    col1, col2 = st.columns(2)

    with col1:

        simple_card(
            "Accuracy",
            "Mengukur proporsi seluruh prediksi yang benar "
            "dibandingkan dengan keseluruhan data."
        )

        simple_card(
            "Precision",
            "Mengukur ketepatan model ketika memprediksi "
            "kategori Satisfied."
        )

    with col2:

        simple_card(
            "Recall",
            "Mengukur kemampuan model menemukan data yang "
            "sebenarnya termasuk kategori Satisfied."
        )

        simple_card(
            "F1-Score",
            "Merupakan rata-rata harmonis antara Precision dan Recall."
        )

    section_title("Kesimpulan")

    st.write("""
    Berdasarkan hasil pengujian, XGBoost memperoleh nilai Accuracy,
    Recall, dan F1-Score sedikit lebih tinggi dibandingkan MLP.
    XGBoost juga memiliki waktu pelatihan yang lebih singkat.

    Sementara itu, MLP memperoleh nilai Precision sedikit lebih tinggi.
    Kedua model menunjukkan performa klasifikasi yang baik dengan
    keunggulan pada metrik yang berbeda.
    """)


# =========================================================
# 14. TENTANG
# =========================================================

elif menu == "Tentang":

    page_header(
        "Tentang Penelitian",
        "Informasi mengenai penelitian klasifikasi tingkat "
        "kepuasan penumpang pesawat."
    )

    section_title("Deskripsi Penelitian")

    st.write("""
    Penelitian ini membahas klasifikasi tingkat kepuasan penumpang
    pesawat menggunakan algoritma Multilayer Perceptron (MLP) dan
    Extreme Gradient Boosting (XGBoost).

    Sistem digunakan untuk memprediksi apakah seorang penumpang
    termasuk kategori puas (Satisfied) atau netral/tidak puas
    (Neutral or Dissatisfied) berdasarkan karakteristik penumpang,
    informasi perjalanan, dan penilaian layanan penerbangan.
    """)

    section_title("Metode yang Digunakan")

    col1, col2 = st.columns(2)

    with col1:

        simple_card(
            "Multilayer Perceptron (MLP)",
            "Algoritma jaringan saraf tiruan yang terdiri dari "
            "beberapa lapisan neuron untuk mempelajari pola hubungan "
            "antara fitur input dan target klasifikasi."
        )

    with col2:

        simple_card(
            "XGBoost",
            "Algoritma ensemble learning berbasis decision tree "
            "yang menggabungkan beberapa model secara bertahap "
            "untuk meningkatkan performa klasifikasi."
        )

    section_title("Dataset")

    st.write("""
    Dataset yang digunakan adalah Airline Passenger Satisfaction
    yang bersumber dari Kaggle.

    Dataset mencakup informasi demografis penumpang, karakteristik
    perjalanan, serta penilaian terhadap berbagai layanan maskapai.
    """)

    st.markdown(
        "[Sumber dataset: Kaggle - Airline Passenger Satisfaction]"
        "(https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)"
    )

    section_title("Teknologi")

    col1, col2, col3 = st.columns(3)

    with col1:
        simple_card(
            "Python",
            "Bahasa pemrograman untuk pengolahan data dan "
            "pengembangan model."
        )

    with col2:
        simple_card(
            "TensorFlow & Scikit-learn",
            "Library untuk preprocessing data dan pengembangan "
            "model Machine Learning."
        )

    with col3:
        simple_card(
            "Streamlit",
            "Framework Python untuk membangun aplikasi berbasis web."
        )

    section_title("Identitas Proyek")

    st.write("""
    **Judul:** Klasifikasi Tingkat Kepuasan Penumpang Pesawat
    Menggunakan Multilayer Perceptron dan XGBoost Berbasis Web

    **Nama:** Muhammad Rayya Anugrahing Gusty

    **Kegiatan:** Ujian Akhir Praktikum Machine Learning
    """)


# =========================================================
# 15. FOOTER
# =========================================================

if menu != "Beranda":

    st.markdown("""
    <div class="footer">
        UJIAN AKHIR PRAKTIKUM MACHINE LEARNING
        <br><br>
        AIRLINE PASSENGER SATISFACTION CLASSIFICATION
    </div>
    """, unsafe_allow_html=True)

Nama : Muhammad Rayya Anugrahing Gusty
Nim : 202310370311298
Link Webksite : https://airline-satisfaction-mlp-xgb.streamlit.app/

# Klasifikasi Tingkat Kepuasan Penumpang Pesawat Menggunakan Multilayer Perceptron dan XGBoost Berbasis Web

## Deskripsi Project

Project ini merupakan implementasi Machine Learning untuk melakukan klasifikasi tingkat kepuasan penumpang pesawat berdasarkan karakteristik penumpang dan pengalaman pelayanan selama penerbangan.

Penelitian ini menggunakan dua algoritma Machine Learning, yaitu **Multilayer Perceptron (MLP)** dan **Extreme Gradient Boosting (XGBoost)**. Kedua algoritma dibandingkan untuk mengetahui model yang memberikan performa terbaik dalam mengklasifikasikan tingkat kepuasan penumpang.

Model yang telah dilatih kemudian diintegrasikan ke dalam aplikasi berbasis web menggunakan Streamlit agar pengguna dapat melakukan prediksi secara interaktif.

## Tujuan Project

1. Membangun model klasifikasi tingkat kepuasan penumpang pesawat.
2. Mengimplementasikan algoritma Multilayer Perceptron dan XGBoost.
3. Membandingkan performa kedua algoritma berdasarkan hasil evaluasi.
4. Mengembangkan aplikasi web untuk melakukan prediksi tingkat kepuasan penumpang.

## Dataset

Dataset yang digunakan adalah **Airline Passenger Satisfaction Dataset**.

Informasi dataset:
- Total data: 129.880 baris.
- Data training: 103.904 baris.
- Data testing: 25.976 baris.
- Jumlah kolom awal: 25.
- Target klasifikasi:
  - Neutral or Dissatisfied
  - Satisfied

Dataset berisi informasi demografis penumpang, karakteristik perjalanan, jarak penerbangan, penilaian pelayanan, serta keterlambatan penerbangan.

## Metodologi

### 1. Data Preprocessing

Tahapan preprocessing meliputi:
- Menghapus kolom yang tidak diperlukan.
- Menangani missing values.
- Melakukan encoding pada data kategorikal.
- Melakukan normalisasi menggunakan StandardScaler.
- Memisahkan fitur dan target.
- Menyiapkan data training dan testing.

### 2. Multilayer Perceptron (MLP)

MLP merupakan algoritma Artificial Neural Network yang digunakan untuk mempelajari pola hubungan antara karakteristik penumpang dan tingkat kepuasan.

### 3. Extreme Gradient Boosting (XGBoost)

XGBoost merupakan algoritma ensemble learning berbasis gradient boosting yang digunakan untuk melakukan klasifikasi dan meningkatkan performa prediksi.

### 4. Evaluasi Model

Evaluasi model dilakukan menggunakan metrik:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Hasil Evaluasi Model

Berikut hasil pengujian model pada data testing:

| Metrik | MLP | XGBoost |
|---|---:|---:|
| Accuracy | 96,13% | **96,34%** |
| Precision | **97,34%** | 97,30% |
| Recall | 93,75% | **94,27%** |
| F1-Score | 95,51% | **95,76%** |
| Training Time | 16,91 detik | **1,91 detik** |

### Kesimpulan

Berdasarkan hasil evaluasi, XGBoost memperoleh nilai Accuracy, Recall, dan F1-Score lebih tinggi dibandingkan MLP. XGBoost juga memiliki waktu training yang lebih singkat.

Sementara itu, MLP memperoleh nilai Precision sedikit lebih tinggi dibandingkan XGBoost.

Dengan demikian, XGBoost menunjukkan performa keseluruhan yang lebih baik pada eksperimen ini.

## Fitur Aplikasi Web

Aplikasi dikembangkan menggunakan Streamlit dengan beberapa halaman utama:

1. **Dashboard** – Menampilkan informasi dataset dan ringkasan performa model.
2. **Prediksi** – Memungkinkan pengguna memasukkan data penumpang untuk memperoleh hasil prediksi.
3. **Evaluasi Model** – Menampilkan perbandingan performa MLP dan XGBoost.
4. **Tentang** – Menampilkan informasi mengenai project dan metode yang digunakan.

## Teknologi yang Digunakan

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- XGBoost
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## Struktur Repository

```text
UAP-Machine-Learning/
│
├── Dataset/
│   ├── airline_passenger_satisfaction.zip
│   └── airline_passenger_satisfaction/
│       ├── train.csv
│       └── test.csv
│
├── models/
│   ├── mlp_model.keras
│   └── xgb_model.pkl
│
├── results/
│   └── model_comparison.csv
│
├── app.py
├── preprocessing.py
├── train.py
├── check_dataset.py
├── preprocessor.pkl
├── X_train.npy
├── X_test.npy
├── y_train.npy
├── y_test.npy
├── requirements.txt
└── README.md
```

## Cara Menjalankan Project

### 1. Clone Repository

```bash
git clone https://github.com/Imnotry/UAP-Machine-Learning.git
```

### 2. Masuk ke Folder Project

```bash
cd UAP-Machine-Learning
```

### 3. Membuat Virtual Environment

```bash
python -m venv .venv
```

### 4. Mengaktifkan Virtual Environment

Untuk Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi dapat diakses melalui browser menggunakan alamat lokal yang ditampilkan pada terminal.

## Pengembang

**Muhammad Rayya Anugrahing Gusty**

Project ini dibuat untuk memenuhi tugas Ujian Akhir Praktikum (UAP) mata kuliah Pembelajaran Mesin.

---

**Machine Learning | Classification | Multilayer Perceptron | XGBoost | Streamlit**


import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

# =====================================
# 1. MEMBACA DATASET
# =====================================

train_df = pd.read_csv(
    "Dataset/airline_passenger_satisfaction/train.csv"
)

test_df = pd.read_csv(
    "Dataset/airline_passenger_satisfaction/test.csv"
)

print("Dataset berhasil dibaca!")

# =====================================
# 2. MENGHAPUS KOLOM TIDAK DIPERLUKAN
# =====================================

drop_columns = ["Unnamed: 0", "id"]

train_df.drop(columns=drop_columns, inplace=True)
test_df.drop(columns=drop_columns, inplace=True)

# =====================================
# 3. MEMISAHKAN FITUR DAN TARGET
# =====================================

X_train = train_df.drop(columns=["satisfaction"])
y_train = train_df["satisfaction"]

X_test = test_df.drop(columns=["satisfaction"])
y_test = test_df["satisfaction"]

# =====================================
# 4. ENCODING TARGET
# =====================================

y_train = (y_train == "satisfied").astype(int)
y_test = (y_test == "satisfied").astype(int)

# =====================================
# 5. IDENTIFIKASI KOLOM
# =====================================

numeric_columns = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()

# =====================================
# 6. PREPROCESSING NUMERIK
# =====================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# =====================================
# 7. PREPROCESSING KATEGORIKAL
# =====================================

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# =====================================
# 8. MENGGABUNGKAN PREPROCESSING
# =====================================

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# =====================================
# 9. TRANSFORMASI DATA
# =====================================

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# =====================================
# 10. MENYIMPAN HASIL
# =====================================

joblib.dump(preprocessor, "preprocessor.pkl")

np.save("X_train.npy", X_train_processed.toarray()
        if hasattr(X_train_processed, "toarray")
        else X_train_processed)

np.save("X_test.npy", X_test_processed.toarray()
        if hasattr(X_test_processed, "toarray")
        else X_test_processed)

np.save("y_train.npy", y_train.to_numpy())
np.save("y_test.npy", y_test.to_numpy())

print("\n===== HASIL PREPROCESSING =====")
print("X Train:", X_train_processed.shape)
print("X Test :", X_test_processed.shape)
print("Preprocessing berhasil!")

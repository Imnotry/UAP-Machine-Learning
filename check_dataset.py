
import pandas as pd

# Membaca dataset
train_path = "Dataset/airline_passenger_satisfaction/train.csv"
test_path = "Dataset/airline_passenger_satisfaction/test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Informasi dataset
print("===== DATASET TRAIN =====")
print("Jumlah data:", train_df.shape[0])
print("Jumlah kolom:", train_df.shape[1])

print("\n===== DATASET TEST =====")
print("Jumlah data:", test_df.shape[0])
print("Jumlah kolom:", test_df.shape[1])

print("\n===== NAMA KOLOM =====")
print(train_df.columns.tolist())

print("\n===== 5 DATA PERTAMA =====")
print(train_df.head())

print("\n===== DISTRIBUSI TARGET =====")
print(train_df["satisfaction"].value_counts())

print("\n===== INFORMASI DATA =====")
train_df.info()

print("\n===== MISSING VALUES =====")
print(train_df.isnull().sum())

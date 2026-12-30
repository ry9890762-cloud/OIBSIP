import pandas as pd

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

print("CREDIT CARD FRAUD DETECTION")
print("=" * 40)

# Dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nClass Distribution:")
print(df["Class"].value_counts())

print("\nFraud Percentage:")
print(df["Class"].value_counts(normalize=True) * 100)

print("\nStatistical Summary:")
print(df.describe())

print("\nDataset inspection completed!")
import pandas as pd
from pathlib import Path

# Load original dataset
file_path = Path.home() / "Downloads" / "OIBSIP_Data_Cleaning_Practice_Dataset.csv"
df = pd.read_csv(file_path)

# Store original data information
original_rows = len(df)
original_missing = df.isnull().sum().sum()
original_duplicates = df.duplicated().sum()
print("Original rows:", len(df))

# Remove duplicate records
df = df.drop_duplicates()

# Clean text columns
for col in ["Customer_ID", "Product", "Category", "City", "Payment_Mode"]:
    df[col] = df[col].astype("string").str.strip()

# Standardize text
df["Product"] = df["Product"].str.title()
df["Category"] = df["Category"].str.title()
df["City"] = df["City"].str.title()
df["Payment_Mode"] = df["Payment_Mode"].str.title()

# Convert date format
df["Order_Date"] = pd.to_datetime(
    df["Order_Date"], errors="coerce"
)

# Fill missing dates with most common date
df["Order_Date"] = df["Order_Date"].fillna(
    df["Order_Date"].mode()[0]
)

# Handle missing values
df["Customer_ID"] = df["Customer_ID"].fillna("Unknown")
df["City"] = df["City"].fillna("Unknown")
df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median())
df["Unit_Price"] = df["Unit_Price"].fillna(df["Unit_Price"].median())

# Save cleaned data
output_path = Path.home() / "Downloads" / "cleaned_data.csv"
df.to_csv(output_path, index=False)

print("\nCleaning completed!")
print("Remaining missing values:")
print(df.isnull().sum())
print("\nCleaned dataset saved at:", output_path)

# Data Cleaning Report
print("\n========== DATA CLEANING REPORT ==========")

print("Original Rows:", original_rows)
print("Final Rows:", len(df))

print("Missing Values Before:", original_missing)
print("Missing Values After:", df.isnull().sum().sum())

print("Duplicates Before:", original_duplicates)
print("Duplicates After:", df.duplicated().sum())

print("==========================================")

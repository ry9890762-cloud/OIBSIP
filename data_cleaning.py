import pandas as pd

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

print("Original Dataset Shape:", df.shape)

# Check missing values
print("\nMissing Values:", df.isnull().sum().sum())

# Remove duplicate records
df = df.drop_duplicates()

print("\nAfter Removing Duplicates:", df.shape)

# Save cleaned dataset
df.to_csv("output/cleaned_creditcard.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")

print("\nFinal Class Distribution:")
print(df["Class"].value_counts())
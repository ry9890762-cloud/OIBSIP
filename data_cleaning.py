import pandas as pd

red = pd.read_csv("dataset/winequality-red.csv", sep=";")
white = pd.read_csv("dataset/winequality-white.csv", sep=";")

red["wine_type"] = "Red"
white["wine_type"] = "White"

data = pd.concat([red, white], ignore_index=True)

print("Original Shape:", data.shape)
print("\nMissing Values:", data.isnull().sum().sum())
print("Duplicate Rows:", data.duplicated().sum())

# Remove duplicates
data = data.drop_duplicates()

# Check cleaned data
print("\nCleaned Shape:", data.shape)
print("Remaining Duplicates:", data.duplicated().sum())

# Save cleaned dataset
data.to_csv("output/cleaned_wine_data.csv", index=False)

print("\nData Cleaning Completed!")
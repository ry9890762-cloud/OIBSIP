import pandas as pd

# Load datasets
red = pd.read_csv("dataset/winequality-red.csv", sep=";")
white = pd.read_csv("dataset/winequality-white.csv", sep=";")

print("RED WINE DATASET")
print("Shape:", red.shape)
print("\nMissing Values:\n", red.isnull().sum())
print("\nDuplicates:", red.duplicated().sum())
print("\nQuality Distribution:\n", red["quality"].value_counts().sort_index())

print("\nWHITE WINE DATASET")
print("Shape:", white.shape)
print("\nMissing Values:\n", white.isnull().sum())
print("\nDuplicates:", white.duplicated().sum())
print("\nQuality Distribution:\n", white["quality"].value_counts().sort_index())

# Save combined dataset
red["wine_type"] = "Red"
white["wine_type"] = "White"

combined = pd.concat([red, white], ignore_index=True)
combined.to_csv("output/combined_wine_data.csv", index=False)

print("\nCombined Dataset Shape:", combined.shape)
print("\nAnalysis completed successfully!")
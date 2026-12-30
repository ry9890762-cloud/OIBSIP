import pandas as pd

data = pd.read_csv("output/cleaned_wine_data.csv")

# Create new features
data["total_acidity"] = (
    data["fixed acidity"] + data["volatile acidity"]
)

data["sulfur_ratio"] = (
    data["free sulfur dioxide"] /
    (data["total sulfur dioxide"] + 1)
)

data["alcohol_density_ratio"] = (
    data["alcohol"] / data["density"]
)

print("New Features Created:")
print(data[[
    "total_acidity",
    "sulfur_ratio",
    "alcohol_density_ratio"
]].head())

data.to_csv(
    "output/feature_engineered_wine_data.csv",
    index=False
)

print("\nFeature Engineering Completed!")
print("New Dataset Shape:", data.shape)
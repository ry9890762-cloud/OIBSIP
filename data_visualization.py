import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("graphs", exist_ok=True)

data = pd.read_csv("output/cleaned_wine_data.csv")

# 1. Wine Type Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=data, x="wine_type")
plt.title("Red Wine vs White Wine Distribution")
plt.savefig("graphs/wine_type_distribution.png")
plt.close()

# 2. Quality Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=data, x="quality", hue="wine_type")
plt.title("Wine Quality Distribution")
plt.savefig("graphs/quality_distribution.png")
plt.close()

# 3. Alcohol vs Quality
plt.figure(figsize=(8, 5))
sns.boxplot(data=data, x="quality", y="alcohol")
plt.title("Alcohol Content vs Wine Quality")
plt.savefig("graphs/alcohol_vs_quality.png")
plt.close()

print("All visualization graphs saved successfully!")
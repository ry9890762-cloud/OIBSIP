import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("output/cleaned_wine_data.csv")

numeric_data = data.drop(columns=["wine_type"])

plt.figure(figsize=(12, 9))

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Wine Quality Correlation Heatmap")
plt.tight_layout()
plt.savefig("graphs/correlation_heatmap.png")
plt.close()

print("Correlation Heatmap Created Successfully!")
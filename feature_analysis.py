import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("graphs", exist_ok=True)

data = pd.read_csv("output/cleaned_wine_data.csv")

X = data.drop(columns=["quality", "wine_type"])
y = data["quality"]

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X, y)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
)

print("FEATURE IMPORTANCE")
print(importance)

importance.to_csv(
    "output/feature_importance.csv", index=False
)

plt.figure(figsize=(10, 6))
plt.barh(importance["Feature"], importance["Importance"])
plt.xlabel("Importance Score")
plt.title("Wine Quality Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("graphs/feature_importance.png")
plt.close()

print("\nFeature Analysis Completed!")
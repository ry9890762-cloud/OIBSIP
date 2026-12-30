import pandas as pd
import matplotlib.pyplot as plt

results = pd.read_csv("output/model_comparison.csv")

plt.figure(figsize=(8, 5))
plt.bar(results["Model"], results["Accuracy"])

plt.title("Wine Quality Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(results["Accuracy"]):
    plt.text(i, value + 1, f"{value}%")

plt.tight_layout()
plt.savefig("graphs/model_comparison.png")
plt.close()

print("Model comparison graph saved successfully!")
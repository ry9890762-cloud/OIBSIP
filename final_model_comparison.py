import pandas as pd
import matplotlib.pyplot as plt

before = pd.read_csv("output/model_comparison.csv")
after = pd.read_csv("output/improved_model_comparison.csv")

plt.figure(figsize=(10, 6))

x = range(len(before))

plt.bar(
    [i - 0.2 for i in x],
    before["Accuracy"],
    width=0.4,
    label="Before Feature Engineering"
)

plt.bar(
    [i + 0.2 for i in x],
    after["Accuracy"],
    width=0.4,
    label="After Feature Engineering"
)

plt.xticks(list(x), before["Model"])
plt.ylabel("Accuracy (%)")
plt.title("Model Performance Before vs After Feature Engineering")
plt.legend()
plt.tight_layout()

plt.savefig("graphs/final_model_comparison.png")
plt.close()

print("Final comparison graph saved successfully!")
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("output/cleaned_creditcard.csv")

# 1. Transaction Class Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Class")
plt.title("Normal vs Fraud Transactions")
plt.xlabel("Transaction Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.savefig("graphs/class_distribution.png")
plt.close()

# 2. Transaction Amount Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.savefig("graphs/amount_distribution.png")
plt.close()

# 3. Fraud vs Normal Amount
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Class", y="Amount")
plt.title("Transaction Amount: Normal vs Fraud")
plt.xlabel("Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Amount")
plt.savefig("graphs/fraud_amount_comparison.png")
plt.close()

print("All graphs created successfully!")
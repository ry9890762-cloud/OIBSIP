import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("retail_sales_csv.csv")

print("\n===== RETAIL SALES DATA ANALYSIS =====")

print("\n1. First 5 Records:")
print(df.head())

print("\n2. Dataset Shape:")
print(df.shape)

print("\n3. Column Information:")
print(df.info())

print("\n4. Missing Values:")
print(df.isnull().sum())

print("\n5. Duplicate Rows:")
print(df.duplicated().sum())

print("\n6. Statistical Summary:")
print(df.describe())

print("\n7. Total Revenue:")
print(df["Total_Sales"].sum())

print("\n8. Sales by Product Category:")
print(df.groupby("Product_Category")["Total_Sales"].sum())

print("\n9. Sales by City:")
print(df.groupby("City")["Total_Sales"].sum())

print("\n10. Sales by Payment Method:")
print(df["Payment_Method"].value_counts())

# Graph 1: Category Sales
df.groupby("Product_Category")["Total_Sales"].sum().sort_values().plot(
    kind="bar", title="Sales by Product Category"
)
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("category_sales.png")
plt.show()

# Graph 2: City Sales
df.groupby("City")["Total_Sales"].sum().sort_values().plot(
    kind="bar", title="Sales by City"
)
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("city_sales.png")
plt.show()

# Graph 3: Payment Method
df["Payment_Method"].value_counts().plot(
    kind="bar", title="Payment Method Distribution"
)
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("payment_method.png")
plt.show()

print("\nAnalysis completed. Graphs saved successfully.")
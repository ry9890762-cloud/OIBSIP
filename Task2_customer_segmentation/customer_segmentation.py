import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("customer_segmentation.csv")

print("CUSTOMER SEGMENTATION ANALYSIS")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

# Check required columns
required = ["Customer_ID", "Order_Date", "Total_Sales"]

if not all(col in df.columns for col in required):
    print("\nRequired columns are missing. Please check the dataset.")
    exit()

# Prepare data
df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
df["Total_Sales"] = pd.to_numeric(df["Total_Sales"], errors="coerce")

data = df.dropna(subset=["Customer_ID", "Total_Sales"]).copy()

# Customer-level analysis
customers = data.groupby("Customer_ID").agg(
    Total_Purchases=("Transaction_ID", "count"),
    Total_Spending=("Total_Sales", "sum"),
    Average_Order_Value=("Total_Sales", "mean"),
    Last_Purchase=("Order_Date", "max")
).reset_index()

# Calculate recency
reference_date = data["Order_Date"].max() + pd.Timedelta(days=1)
customers["Recency_Days"] = (
    reference_date - customers["Last_Purchase"]
).dt.days

# Segment customers by spending
low = customers["Total_Spending"].quantile(0.33)
high = customers["Total_Spending"].quantile(0.67)

def segment_customer(spending):
    if spending >= high:
        return "High Value"
    elif spending >= low:
        return "Medium Value"
    else:
        return "Low Value"

customers["Customer_Segment"] = customers["Total_Spending"].apply(
    segment_customer
)

print("\nCustomer Summary:")
print(customers.head(10))

print("\nSegment Count:")
print(customers["Customer_Segment"].value_counts())

print("\nAverage Spending by Segment:")
print(customers.groupby("Customer_Segment")["Total_Spending"].mean())

# Save customer analysis
customers.to_csv("customer_segments.csv", index=False)

# Graph 1: Customer Segments
customers["Customer_Segment"].value_counts().plot(
    kind="bar", title="Customer Segmentation"
)
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("customer_segments.png")
plt.show()

# Graph 2: Spending by Segment
customers.groupby("Customer_Segment")["Total_Spending"].mean().plot(
    kind="bar", title="Average Spending by Customer Segment"
)
plt.ylabel("Average Spending")
plt.tight_layout()
plt.savefig("segment_spending.png")
plt.show()

print("\nCustomer Segmentation Analysis Completed!")
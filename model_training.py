import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("output/cleaned_house_price_dataset.csv")

# Convert categorical columns into numerical columns
df = pd.get_dummies(
    df,
    columns=["Location", "Parking", "Furnishing_Status"],
    drop_first=True
)

# Select input features and target
X = df.drop(columns=["House_ID", "Price_in_Lakhs"])
y = df["Price_in_Lakhs"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict prices
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Training Completed!")
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("R2 Score:", round(r2, 4))

# Save actual vs predicted graph
plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual House Price (Lakhs)")
plt.ylabel("Predicted House Price (Lakhs)")
plt.title("Actual vs Predicted House Prices")
plt.savefig("graphs/actual_vs_predicted.png")
plt.close()

print("Graph saved successfully!")
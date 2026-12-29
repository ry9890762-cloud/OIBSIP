import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("output/cleaned_house_price_dataset.csv")

df = pd.get_dummies(
    df,
    columns=["Location", "Parking", "Furnishing_Status"],
    drop_first=True
)

X = df.drop(columns=["House_ID", "Price_in_Lakhs"])
y = df["Price_in_Lakhs"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, "output/house_price_model.pkl")
joblib.dump(X.columns.tolist(), "output/model_columns.pkl")

print("Model saved successfully!")
import pandas as pd
import joblib

# Load saved model and columns
model = joblib.load("output/house_price_model.pkl")
model_columns = joblib.load("output/model_columns.pkl")

# Enter house details
house = {
    "Area_sqft": 1000,
    "Bedrooms": 2,
    "Bathrooms": 2,
    "Age_of_House": 5,
    "Floor": 3,
    "Distance_from_City_Center_km": 10,
    "Location_Mumbai": 1,
    "Parking_Yes": 1,
    "Furnishing_Status_Unfurnished": 0
}

# Prepare input
input_data = pd.DataFrame([house])
input_data = input_data.reindex(columns=model_columns, fill_value=0)

# Predict price
predicted_price = model.predict(input_data)[0]

print("--------------------------------")
print("HOUSE PRICE PREDICTION")
print("--------------------------------")
print("Area: 1000 sqft")
print("Bedrooms: 2")
print("Bathrooms: 2")
print("Predicted House Price:", round(predicted_price, 2), "Lakhs")
print("--------------------------------")
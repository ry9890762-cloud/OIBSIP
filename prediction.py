import pandas as pd
import joblib

model = joblib.load("output/improved_svc.pkl")

sample = pd.DataFrame([{
    "fixed acidity": 7.4,
    "volatile acidity": 0.70,
    "citric acid": 0.00,
    "residual sugar": 1.9,
    "chlorides": 0.076,
    "free sulfur dioxide": 11,
    "total sulfur dioxide": 34,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4,
    "total_acidity": 8.10,
    "sulfur_ratio": 11 / 35,
    "alcohol_density_ratio": 9.4 / 0.9978
}])

result = model.predict(sample)

print("Predicted Wine Quality:", result[0])
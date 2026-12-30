import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import os

data = pd.read_csv("output/feature_engineered_wine_data.csv")

X = data.drop(columns=["quality", "wine_type"])
y = data["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42,
        class_weight="balanced"
    ),
    "SGD Classifier": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SGDClassifier(random_state=42, max_iter=2000))
    ]),
    "SVC": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ])
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print(name, "Accuracy:", round(acc * 100, 2), "%")

    results.append({
        "Model": name,
        "Accuracy": round(acc * 100, 2)
    })

    os.makedirs("output", exist_ok=True)
    joblib_path = f"output/improved_{name.replace(' ', '_').lower()}.pkl"

    import joblib
    joblib.dump(model, joblib_path)

pd.DataFrame(results).to_csv(
    "output/improved_model_comparison.csv", index=False
)

print("\nImproved Model Training Completed!")
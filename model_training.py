import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

os.makedirs("output", exist_ok=True)

data = pd.read_csv("output/cleaned_wine_data.csv")

X = data.drop(columns=["quality", "wine_type"])
y = data["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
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
    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions, zero_division=0))

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2)
    })

    joblib.dump(model, f"output/{name.replace(' ', '_').lower()}_model.pkl")

results_df = pd.DataFrame(results)
results_df.to_csv("output/model_comparison.csv", index=False)

print("\nMODEL COMPARISON")
print(results_df)
print("\nModel Training Completed!")
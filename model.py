# model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def train_model(input_path):
    df = pd.read_csv(input_path)

    # Features & target
    X = df.drop('Exited', axis=1)
    y = df['Exited']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Predict & evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Accuracy: {accuracy:.2%}")

    # Save model & metadata
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, 'model/churn_model.pkl')
    joblib.dump(X.columns.tolist(), 'model/feature_names.pkl')
    joblib.dump(accuracy, 'model/model_accuracy.pkl')
    joblib.dump(model.feature_importances_.tolist(), 'model/feature_importances.pkl')
    print("✅ Model, features & metrics saved")

if __name__ == "__main__":
    train_model('data/processed/cleaned_featured.csv')

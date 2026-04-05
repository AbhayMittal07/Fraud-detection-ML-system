# main.py

from src.data_ingestion import load_data
from src.preprocessing import preprocess
from src.train import train_model
from src.evaluate import evaluate
from src.drift_detection import run_drift_report

import pandas as pd


def run_pipeline():

    print("📥 Loading training data...")
    df = load_data("data/creditcard.csv")

    print("⚙️ Preprocessing training data...")
    X_train, X_test, y_train, y_test = preprocess(df)

    print("🤖 Training model...")
    model = train_model(X_train, y_train)

    print("📊 Evaluating model...")
    roc = evaluate(model, X_test, y_test)

    print("\n🎯 ROC-AUC Score:", roc)

    # -------------------------------
    # 🚨 DRIFT DETECTION STEP (FIXED)
    # -------------------------------
    print("\n🔍 Running Drift Detection...")

    try:
        new_df = load_data("drift detection\data\creditcard.csv")

        # Preprocess new data
        X_new, _, _, _ = preprocess(new_df)

        # ✅ Convert numpy arrays → DataFrame
        feature_names = df.drop(columns=['Class']).columns

        X_train_df = pd.DataFrame(X_train, columns=feature_names)
        X_new_df = pd.DataFrame(X_new, columns=feature_names)

        # Run drift detection
        drift_found, report = run_drift_report(X_train_df, X_new_df)

        if drift_found:
            print("\n⚠️ ALERT: Data drift detected! Consider retraining the model.")
        else:
            print("\n✅ No drift detected. Model is stable.")

    except FileNotFoundError:
        print("\n⚠️ No new data found for drift detection. Skipping step.")

    print("\n✅ Pipeline Completed Successfully.")


if __name__ == "__main__":
    run_pipeline()
from src.data_ingestion import load_data
from src.preprocessing import preprocess
from src.train import train_model
from src.evaluate import evaluate

def run_pipeline():

    print("Loading data...")
    df = load_data("data/creditcard.csv")

    print("Preprocessing...")
    X_train, X_test, y_train, y_test = preprocess(df)

    print("Training model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    roc = evaluate(model, X_test, y_test)

    print("\nROC-AUC Score:", roc)
    print("\nPipeline Completed Successfully.")

if __name__ == "__main__":
    run_pipeline()
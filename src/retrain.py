from src.data_ingestion import load_data
from src.preprocessing import preprocess
from src.train import train_model

def retrain_model(data_path):

    df = load_data(data_path)
    X_train, X_test, y_train, y_test = preprocess(df)

    model = train_model(X_train, y_train)

    print("Model retrained successfully.")
    return model
from sklearn.metrics import classification_report, roc_auc_score

def evaluate(model, X_test, y_test):

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))

    roc = roc_auc_score(y_test, probs)
    print("ROC-AUC Score:", roc)

    return roc
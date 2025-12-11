import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import shap
import joblib

def make_data(n=2000):
    rng = np.random.RandomState(42)
    age = rng.randint(21, 70, size=n)
    income = rng.normal(50000, 15000, size=n)
    debt_ratio = rng.rand(n)
    loan_amount = rng.normal(15000, 7000, size=n)
    X = pd.DataFrame({'age': age, 'income': income, 'debt_ratio': debt_ratio, 'loan_amount': loan_amount})
    y = ((income/1000) - (debt_ratio*50) + (age/10) + rng.randn(n)) > 50
    return X, y.astype(int)

if __name__ == '__main__':
    X, y = make_data(1000)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print('Accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    joblib.dump(clf, 'loan_rf.joblib')
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test)
    print('Computed SHAP values (array shapes):', [sv.shape for sv in shap_values])

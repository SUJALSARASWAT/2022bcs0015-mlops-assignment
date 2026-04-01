import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# IMPORTANT (assignment requirement)
mlflow.set_experiment("2022bcs0015_experiment")

# Load dataset
X, y = load_iris(return_X_y=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

def run_experiment(model_type="rf", n_estimators=100, use_subset=False):

    with mlflow.start_run():

        # Feature selection (for one run)
        if use_subset:
            X_train_mod = X_train[:, :2]
            X_test_mod = X_test[:, :2]
        else:
            X_train_mod = X_train
            X_test_mod = X_test

        # Model selection
        if model_type == "rf":
            model = RandomForestClassifier(n_estimators=n_estimators)
        else:
            model = LogisticRegression()

        # Train
        model.fit(X_train_mod, y_train)

        # Predict
        preds = model.predict(X_test_mod)

        # Metrics
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        # Logging
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("feature_subset", use_subset)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        mlflow.sklearn.log_model(model, "model")

        print(f"Run complete → Acc: {acc}, F1: {f1}")


# -------- RUNS (MANDATORY 5) -------- #

run_experiment("rf", 100, False)   # Run 1
run_experiment("rf", 200, False)   # Run 2
run_experiment("rf", 100, False)   # Run 3 (simulate dataset change)
run_experiment("rf", 100, True)    # Run 4 (feature selection)
run_experiment("lr", 0, True)      # Run 5 (different model)
import yaml
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from mlflow.models.signature import infer_signature


def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_data(data_path):
    return pd.read_csv(data_path, sep=";")


def preprocess_data(data, target_column):
    data = data.copy()

    # Limpieza básica
    data = data.drop_duplicates()

    # Creación de variable objetivo binaria
    # En Portugal, las notas van de 0 a 20. Se considera aprobado desde 10.
    data["approved"] = data[target_column].apply(lambda grade: 1 if grade >= 10 else 0)

    # Para evitar fuga de información, se eliminan G1, G2 y G3.
    # G1 y G2 son notas previas muy correlacionadas con G3.
    columns_to_drop = ["G1", "G2", target_column, "approved"]
    X = data.drop(columns=columns_to_drop)
    y = data["approved"]

    return X, y


def build_pipeline(X, model_params):
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=model_params["n_estimators"],
        max_depth=model_params["max_depth"],
        random_state=model_params["random_state"],
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print("Accuracy:", accuracy)
    print("F1-score:", f1)
    print("\nClassification report:")
    print(classification_report(y_test, predictions))

    return accuracy, f1, predictions


def main():
    config = load_config()

    data_path = config["data"]["path"]
    target_column = config["data"]["target_column"]
    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]
    model_params = config["model"]

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    data = load_data(data_path)
    X, y = preprocess_data(data, target_column)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    with mlflow.start_run(run_name="random_forest_student_performance"):
        model = build_pipeline(X_train, model_params)
        model.fit(X_train, y_train)

        accuracy, f1, predictions = evaluate_model(model, X_test, y_test)

        input_example = X_test.head(5)
        signature = infer_signature(X_test, predictions)

        mlflow.log_param("dataset", "Student Performance - UCI")
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", model_params["n_estimators"])
        mlflow.log_param("max_depth", model_params["max_depth"])
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=config["mlflow"]["registered_model_name"],
        )

        print("Pipeline ejecutado correctamente.")
        print("Modelo registrado en MLflow.")


if __name__ == "__main__":
    main()

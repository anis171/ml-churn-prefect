import argparse

import mlflow

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def run_step(args):
    """Executer l'etape choisie (chaque etape reste independante)."""

    if args.step == "prepare":
        prepare_data(args.data)

    elif args.step == "train":
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        train_model(X_train, y_train, args.n_estimators, args.max_depth)

    elif args.step == "evaluate":
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        model = train_model(X_train, y_train, args.n_estimators, args.max_depth)
        evaluate_model(model, X_test, y_test)

    elif args.step == "save":
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        model = train_model(X_train, y_train, args.n_estimators, args.max_depth)
        save_model(model, args.model)

    elif args.step == "load":
        load_model(args.model)

    elif args.step == "all":
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        model = train_model(X_train, y_train, args.n_estimators, args.max_depth)
        evaluate_model(model, X_test, y_test)
        save_model(model, args.model)
        load_model(args.model)

        print("\nPipeline execute avec succes !")


def main():
    """Parser les arguments et lancer l'etape avec MLflow."""

    parser = argparse.ArgumentParser(
        description="Customer Churn Machine Learning Pipeline"
    )

    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="Chemin du fichier CSV"
    )

    parser.add_argument(
        "--model", default="classifier.joblib", help="Nom du fichier modele"
    )

    parser.add_argument(
        "--step",
        choices=["prepare", "train", "evaluate", "save", "load", "all"],
        default="all",
        help="Etape a executer",
    )

    parser.add_argument(
        "--n_estimators", type=int, default=100,
        help="Nombre d'arbres du Random Forest"
    )

    parser.add_argument(
        "--max_depth", type=int, default=None,
        help="Profondeur maximale des arbres"
    )

    args = parser.parse_args()

    # Configuration du serveur MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("churn_prediction_docker")

    if args.step in ("prepare", "load"):
        run_step(args)
    else:
        run_name = f"{args.step}_{args.n_estimators}_{args.max_depth}"
        with mlflow.start_run(run_name=run_name):
            run_step(args)


if __name__ == "__main__":
    main()

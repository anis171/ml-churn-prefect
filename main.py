import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    """Executer une etape choisie du pipeline."""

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

    args = parser.parse_args()

    if args.step == "prepare":
        prepare_data(args.data)

    elif args.step == "train":
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        train_model(X_train, y_train)

    elif args.step == "evaluate":
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        model = train_model(X_train, y_train)
        evaluate_model(model, X_test, y_test)

    elif args.step == "save":
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        model = train_model(X_train, y_train)
        save_model(model, args.model)

    elif args.step == "load":
        load_model(args.model)

    elif args.step == "all":
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        model = train_model(X_train, y_train)
        evaluate_model(model, X_test, y_test)
        save_model(model, args.model)
        load_model(args.model)

        print("\nPipeline execute avec succes !")


if __name__ == "__main__":
    main()

"""Exemple de tests unitaires pour model_pipeline.py."""

import model_pipeline


def test_functions_exist():
    for name in [
        "prepare_data",
        "train_model",
        "evaluate_model",
        "save_model",
        "load_model",
    ]:
        assert callable(getattr(model_pipeline, name))


def test_prepare_data_shapes():
    x_train, x_test, y_train, y_test = model_pipeline.prepare_data(
        "Churn_Modelling.csv"
    )
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert len(x_train) > len(x_test)

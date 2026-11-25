"""
pipeline_prefect.py
Atelier 3 : pipeline MLOps orchestré avec Prefect.

Tasks
    Suivi du code : installer les dépendances, formatage (black),
                    qualité (flake8), sécurité (bandit), test unitaire (pytest)
    Data / modèle : préparer les données, entraîner, sauvegarder,
                    charger, évaluer

Flows
    all       : dépendances + suivi du code + préparation + entraînement
                + sauvegarde + évaluation
    train     : préparation + entraînement (+ sauvegarde)
    evaluate  : préparation + chargement du modèle + évaluation
    code      : formatage + qualité + sécurité + tests unitaires
    install   : installation des dépendances
    clean     : nettoyage des fichiers générés (maintenance)
    api       : lancement de l'API FastAPI de prédiction (app.py)

Utilisation
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow entrainement
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow clean
    python pipeline_prefect.py --flow api
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
# Seuls nos fichiers sont analysés (sinon venv/ serait scanné : très lent)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
REPO_URL = "https://github.com/anis171/ml-churn-prefect.git"  # Étape 06 : URL du repo git distant (laisser vide pour ignorer)
TEST_FILE = "test_model_pipeline.py"

# Contenu du test unitaire (créé automatiquement par la task create_unit_test)
TEST_CODE = '''"""Exemple de tests unitaires pour model_pipeline.py."""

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
'''


def run_command(cmd):
    """Exécute une commande et lève une erreur si elle échoue."""
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec B603


# ======================= TASKS : suivi du code =======================
@task(name="Cloner le repo git")
def clone_repo():
    """Récupère le projet depuis le repo distant (ignoré si REPO_URL est vide)."""
    if not REPO_URL:
        print("REPO_URL vide : étape ignorée.")
        return
    run_command(["git", "clone", REPO_URL, "projet_clone"])


@task(name="1) Installer les dépendances")
def install_dependencies():
    """Installe les paquets listés dans requirements.txt."""
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    """Formate les fichiers du projet avec black."""
    run_command([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    """Vérifie le style et la qualité du code avec flake8."""
    run_command(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length",
            "88",
            "--extend-ignore",
            "E203",
            *PROJECT_FILES,
        ]
    )


@task(name="Sécurité du code (bandit)")
def check_security():
    """Analyse la sécurité du code avec bandit (alertes moyennes et hautes)."""
    run_command([sys.executable, "-m", "bandit", "-q", "-ll", *PROJECT_FILES])


@task(name="Création du test unitaire")
def create_unit_test():
    """Crée le fichier de test unitaire."""
    Path(TEST_FILE).write_text(TEST_CODE, encoding="utf-8")
    print(f"Test unitaire créé : {TEST_FILE}")


@task(name="Exécution des tests unitaires (pytest)")
def run_unit_tests():
    """Exécute les tests unitaires avec pytest."""
    run_command([sys.executable, "-m", "pytest", "-q", TEST_FILE])


# ===================== TASKS : maintenance / API =====================
@task(name="Nettoyage des fichiers générés")
def clean_files():
    """Supprime les caches et le modèle sauvegardé (régénérés par train)."""
    for folder in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(folder, ignore_errors=True)
    Path(MODEL_PATH).unlink(missing_ok=True)
    print("Nettoyage terminé.")


@task(name="Lancement de l'API (uvicorn)")
def start_api():
    """Lance l'API FastAPI (app.py) sur http://127.0.0.1:8000."""
    run_command(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
    )


# ====================== TASKS : data / modèle ======================
@task(name="2) Préparation des données")
def prepare_task():
    """Charge et prétraite les données."""
    return prepare_data(DATA_PATH)


@task(name="3) Entraînement du modèle")
def train_task(x_train, y_train):
    """Entraîne le modèle."""
    return train_model(x_train, y_train)


@task(name="4) Sauvegarde du modèle")
def save_task(model):
    """Sauvegarde le modèle entraîné."""
    save_model(model, MODEL_PATH)


@task(name="5) Chargement du modèle")
def load_task():
    """Charge le modèle sauvegardé."""
    return load_model(MODEL_PATH)


@task(name="6) Évaluation du modèle")
def evaluate_task(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test."""
    return evaluate_model(model, x_test, y_test)


# =========================== FLOWS ===========================
@flow(name="code")
def code_flow():
    """Formatage, qualité, sécurité, création et exécution des tests."""
    format_code()
    check_quality()
    check_security()
    create_unit_test()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Préparation des données et entraînement du modèle."""
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)  # sauvegarde nécessaire pour le flow evaluate


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle et évaluation."""
    # prepare_task redonne x_test / y_test (même random_state que l'entraînement)
    x_train, x_test, y_train, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, x_test, y_test)


@flow(name="install")
def install_flow():
    """Installation des dépendances."""
    install_dependencies()


@flow(name="clean")
def clean_flow():
    """Maintenance : nettoyage des fichiers générés."""
    clean_files()


@flow(name="api")
def api_flow():
    """Lancement de l'API de prédiction (reste actif jusqu'à Ctrl+C)."""
    start_api()


@flow(name="all")
def all_flow():
    """Pipeline complet : dépendances, suivi du code, puis étapes 2-3-4-6."""
    clone_repo()
    install_dependencies()
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
    "api": api_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()


"""
pipeline_prefect.py
Projet MLOps : Customer Churn

Atelier 3 :
- Installation des dependances
- Formatage, qualite et securite du code
- Tests unitaires
- Preparation des donnees
- Entrainement et evaluation du modele
- Lancement de FastAPI

Atelier 4 :
- Docker Build
- Docker Run
- Docker Push
- Continuous Deployment (CD)

Flows :
    all       : pipeline complet
    train     : entrainement
    evaluate  : evaluation
    code      : controle qualite
    install   : installation
    clean     : nettoyage
    api       : lancement API
    cd        : deploiement Docker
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


# ======================== CONFIGURATION ========================

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"

PROJECT_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]

REPO_URL = "https://github.com/anis171/ml-churn-prefect.git"

TEST_FILE = "test_model_pipeline.py"

# Configuration Docker
DOCKER_IMAGE = "anis_4das8_mlops"
DOCKER_CONTAINER = "churn-api"
DOCKER_PORT = "8000"

# IMPORTANT : remplacer par ton vrai nom d'utilisateur Docker Hub
DOCKERHUB_USERNAME = "anisbenkhalifa10"

DOCKERHUB_IMAGE = (
    f"{DOCKERHUB_USERNAME}/{DOCKER_IMAGE}:latest"
)


# ======================== TESTS UNITAIRES ========================

TEST_CODE = '''"""Exemple de tests unitaires."""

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
    x_train, x_test, y_train, y_test = (
        model_pipeline.prepare_data("Churn_Modelling.csv")
    )

    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert len(x_train) > len(x_test)
'''


# ======================== COMMANDE GENERALE ========================

def run_command(cmd):
    """Execute une commande et verifie son resultat."""

    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec B603


# ======================== TASKS : SUIVI DU CODE ========================

@task(name="Cloner le repo git")
def clone_repo():
    """Clone le repository distant."""

    if not REPO_URL:
        print("REPO_URL vide : etape ignoree.")
        return

    if Path("projet_clone").exists():
        print("Le dossier projet_clone existe deja.")
        return

    run_command(["git", "clone", REPO_URL, "projet_clone"])


@task(name="Installer les dependances")
def install_dependencies():
    """Installe les dependances du projet."""

    run_command([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        "requirements.txt",
    ])


@task(name="Formatage du code (black)")
def format_code():
    """Formate le code avec Black."""

    run_command([
        sys.executable,
        "-m",
        "black",
        *PROJECT_FILES,
    ])


@task(name="Qualite du code (flake8)")
def check_quality():
    """Verifie la qualite du code."""

    run_command([
        sys.executable,
        "-m",
        "flake8",
        "--max-line-length",
        "88",
        "--extend-ignore",
        "E203",
        *PROJECT_FILES,
    ])


@task(name="Securite du code (bandit)")
def check_security():
    """Analyse la securite du code."""

    run_command([
        sys.executable,
        "-m",
        "bandit",
        "-q",
        "-ll",
        *PROJECT_FILES,
    ])


@task(name="Creation du test unitaire")
def create_unit_test():
    """Cree le fichier de test unitaire."""

    Path(TEST_FILE).write_text(
        TEST_CODE,
        encoding="utf-8",
    )

    print(f"Test unitaire cree : {TEST_FILE}")


@task(name="Execution des tests unitaires (pytest)")
def run_unit_tests():
    """Execute les tests unitaires."""

    run_command([
        sys.executable,
        "-m",
        "pytest",
        "-q",
        TEST_FILE,
    ])


# ======================== TASKS : MAINTENANCE / API ========================

@task(name="Nettoyage des fichiers generes")
def clean_files():
    """Supprime les caches et le modele."""

    for folder in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(folder, ignore_errors=True)

    Path(MODEL_PATH).unlink(missing_ok=True)

    print("Nettoyage termine.")


@task(name="Lancement de l'API (uvicorn)")
def start_api():
    """Lance l'API FastAPI."""

    run_command([
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ])


# ======================== TASKS : DATA / MODELE ========================

@task(name="Preparation des donnees")
def prepare_task():
    """Charge et prepare les donnees."""

    return prepare_data(DATA_PATH)


@task(name="Entrainement du modele")
def train_task(x_train, y_train):
    """Entraine le modele."""

    return train_model(x_train, y_train)


@task(name="Sauvegarde du modele")
def save_task(model):
    """Sauvegarde le modele."""

    save_model(model, MODEL_PATH)


@task(name="Chargement du modele")
def load_task():
    """Charge le modele sauvegarde."""

    return load_model(MODEL_PATH)


@task(name="Evaluation du modele")
def evaluate_task(model, x_test, y_test):
    """Evalue le modele."""

    return evaluate_model(model, x_test, y_test)


# ======================== TASKS : DOCKER (CD) ========================

@task(name="Docker Build")
def docker_build():
    """Construit l'image Docker du projet."""

    run_command([
        "docker",
        "build",
        "-t",
        DOCKER_IMAGE,
        ".",
    ])

    print("Image Docker construite avec succes.")


@task(name="Docker Run")
def docker_run():
    """Lance le conteneur Docker."""

    # Verifier si le conteneur existe deja
    result = subprocess.run(
        [
            "docker",
            "container",
            "inspect",
            DOCKER_CONTAINER,
        ],
        capture_output=True,
        text=True,
    )

    # Supprimer l'ancien conteneur s'il existe
    if result.returncode == 0:
        print("Ancien conteneur detecte : suppression.")
        run_command([
            "docker",
            "rm",
            "-f",
            DOCKER_CONTAINER,
        ])

    # Lancer le nouveau conteneur
    run_command([
        "docker",
        "run",
        "-d",
        "--name",
        DOCKER_CONTAINER,
        "-p",
        f"{DOCKER_PORT}:8000",
        DOCKER_IMAGE,
    ])

    print("Conteneur Docker lance avec succes.")


@task(name="Docker Push")
def docker_push():
    """Publie l'image sur Docker Hub."""

    if DOCKERHUB_USERNAME == "TON_USERNAME_DOCKERHUB":
        raise ValueError(
            "Configure DOCKERHUB_USERNAME avant le push."
        )

    # Ajouter le tag Docker Hub
    run_command([
        "docker",
        "tag",
        DOCKER_IMAGE,
        DOCKERHUB_IMAGE,
    ])

    # Publier l'image
    run_command([
        "docker",
        "push",
        DOCKERHUB_IMAGE,
    ])

    print("Image publiee sur Docker Hub avec succes.")


# ======================== FLOWS ========================

@flow(name="code")
def code_flow():
    """Controle la qualite du code."""

    format_code()
    check_quality()
    check_security()
    create_unit_test()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Preparation et entrainement."""

    x_train, x_test, y_train, y_test = prepare_task()

    model = train_task(x_train, y_train)

    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Charge et evalue le modele."""

    x_train, x_test, y_train, y_test = prepare_task()

    model = load_task()

    evaluate_task(model, x_test, y_test)


@flow(name="install")
def install_flow():
    """Installation des dependances."""

    install_dependencies()


@flow(name="clean")
def clean_flow():
    """Nettoyage du projet."""

    clean_files()


@flow(name="api")
def api_flow():
    """Lancement de l'API FastAPI."""

    start_api()


@flow(name="all")
def all_flow():
    """Execute le pipeline complet."""

    clone_repo()
    install_dependencies()
    code_flow()

    x_train, x_test, y_train, y_test = prepare_task()

    model = train_task(x_train, y_train)

    save_task(model)

    evaluate_task(model, x_test, y_test)


# ======================== FLOW : CONTINUOUS DEPLOYMENT ========================

@flow(name="cd_flow")
def cd_flow():
    """Continuous Deployment avec Docker."""

    docker_build()

    docker_run()

    docker_push()


# ======================== EXECUTION PRINCIPALE ========================

FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
    "api": api_flow,
    "cd": cd_flow,
}


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Pipeline Prefect - Customer Churn"
    )

    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="all",
    )

    args = parser.parse_args()

    FLOWS[args.flow]()


import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def prepare_data(data_path):
    """Charger et preparer les donnees."""

    df = pd.read_csv(data_path)

    # Encoder la colonne Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Supprimer les colonnes inutiles
    df = df.drop(["Surname", "Geography"], axis=1)

    # Separer les variables et la cible
    X = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    # Supprimer les identifiants
    X = X.drop(["RowNumber", "CustomerId"], axis=1)

    # Diviser les donnees
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    print("Donnees preparees avec succes.")

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """Entrainer le modele Random Forest."""

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    print("Entrainement termine.")

    return model


def evaluate_model(model, X_test, y_test):
    """Evaluer les performances du modele."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy score:", accuracy * 100, "%")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    return accuracy


def save_model(model, model_path):
    """Sauvegarder le modele avec joblib."""

    joblib.dump(model, model_path)

    print("Modele sauvegarde dans :", model_path)


def load_model(model_path):
    """Charger un modele sauvegarde."""

    model = joblib.load(model_path)

    print("Modele charge avec succes.")

    return model

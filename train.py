import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import json

# ── 1. Chargement du dataset ──────────────────────────────────────────────────
print("Chargement du dataset Iris...")
iris = load_iris()
X, y = iris.data, iris.target

# ── 2. Prétraitement simple ───────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 3. Entraînement du modèle ─────────────────────────────────────────────────
print("Entraînement du modèle KNN...")
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# ── 4. Évaluation ─────────────────────────────────────────────────────────────
y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy : {accuracy:.4f}")
print("\nRapport de classification :")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ── 5. Sauvegarde de l'artefact ───────────────────────────────────────────────
artifact = {"model": model, "scaler": scaler, "target_names": list(iris.target_names)}
joblib.dump(artifact, "model.pkl")
print("Modèle sauvegardé dans model.pkl")

# Sauvegarde des métriques dans un fichier JSON (pratique pour la CI)
metrics = {"accuracy": round(accuracy, 4)}
with open("metrics.json", "w") as f:
    json.dump(metrics, f)
print(f"Métriques sauvegardées dans metrics.json : {metrics}")
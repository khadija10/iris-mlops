# ── Image de base légère Python ───────────────────────────────────────────────
FROM python:3.11-slim

# ── Répertoire de travail dans le conteneur ───────────────────────────────────
WORKDIR /app

# ── Installation des dépendances ──────────────────────────────────────────────
# On copie requirements.txt en premier pour profiter du cache Docker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copie des fichiers du projet ──────────────────────────────────────────────
COPY train.py .
COPY app.py .

# ── Entraînement du modèle au moment du build ─────────────────────────────────
# Le model.pkl est généré directement dans l'image
RUN python train.py

# ── Exposition du port ────────────────────────────────────────────────────────
EXPOSE 8000

# ── Démarrage du service API ──────────────────────────────────────────────────
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
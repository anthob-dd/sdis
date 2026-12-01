FROM python:3.12-slim

# Évite les fichiers .pyc et force l'affichage immédiat des logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances d'abord (cache Docker optimisé)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Puis le code
COPY . .

# Utilisateur non-root (bonne pratique)
RUN useradd -m appuser && chown -R appuser /app
USER appuser

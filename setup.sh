#!/usr/bin/env bash

# Aller dans le dossier où se trouve le script
cd "$(dirname "$0")" || exit 1

# Créer le venv en Python 3.12 s'il n'existe pas
if [ ! -d "venv" ]; then
    echo "Création de l'environnement virtuel (Python 3.12)..."
    python3.12 -m venv venv
    source venv/bin/activate
    python -m pip install --upgrade pip
    pip install tensorflow numpy pillow scikit-learn
else
    source venv/bin/activate
fi

echo "Environnement virtuel activé ($(python --version))"
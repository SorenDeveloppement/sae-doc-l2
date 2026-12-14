#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "Creation de l'environnement virtuel..."
    python3 -m venv venv
fi

source venv/bin/activate

echo "Verification des dependances..."
pip install -r requirements.txt

echo "Lancement de l'application..."
python src/main.py
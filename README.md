# sae-doc-l2

This project is a "SAE" for our "DOC" subject: a traffic sign recognition app (Python, CustomTkinter, Keras).

## Attention

Le chargement de l'application peut prendre du temps en raison du chargement des modèles.
Il faut simplement attendre.

## Requirements

- Python 3.12 (TensorFlow does not support newer versions yet)

## Installation

py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

## Usage

Open an image with "Ouvrir une image", then click "Analyser".
Supported image formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.ppm`

## Entrainement des modèles

Pour entrainer les modèles, il faut lancer le fichier `from_scratch.py` ou `transfer_learning.py` dans le dossier `./src/training/` en précisant les paramètres souhaités.

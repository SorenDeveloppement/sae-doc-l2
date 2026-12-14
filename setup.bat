@echo off
cd /d "%~dp0"

if not exist "venv" (
    echo Creation de l'environnement virtuel sous Python 3.12...
    py -3.12 -m venv venv
)

call venv\Scripts\activate.bat

echo Verification des dependances...
pip install -r requirements.txt

echo Lancement de l'application...
python src/main.py

pause
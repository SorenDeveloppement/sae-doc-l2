@echo off
cd /d "%~dp0"
if not exist "venv" (
    py -3.12 -m venv venv
    call venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install tensorflow numpy pillow scikit-learn
) else (
    call venv\Scripts\activate.bat
)
cmd /k
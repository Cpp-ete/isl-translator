@echo off
rem One-command start (Windows): creates a virtualenv, installs dependencies, starts the app.
cd /d "%~dp0"
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
python -m pip install -q -r requirements-import.txt
if errorlevel 1 echo Optional dataset-import libraries could not be installed; the rest still works.
python run.py --open %*

@echo off
cd /d %~dp0

call venv\Scripts\activate
python -m src.plot_accuracy
python -m src.plot_loss
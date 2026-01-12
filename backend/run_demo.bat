@echo off
cd %~dp0
cd src
call ..\venv\Scripts\activate
cd ..
python app.py
pause

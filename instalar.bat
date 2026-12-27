@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Instalando o Rygen ===
where uv >nul 2>nul
if errorlevel 1 (
  echo Instalando o uv ^(gerenciador de Python^)...
  powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
uv venv .venv --python 3.11
if errorlevel 1 goto erro
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 goto erro
echo.
echo Pronto! Agora clique duas vezes em iniciar.bat
pause
exit /b 0
:erro
echo.
echo Deu erro na instalacao. Tire um print desta janela.
pause
exit /b 1

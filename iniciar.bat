@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Rode instalar.bat primeiro.
  pause
  exit /b 1
)
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
.venv\Scripts\python.exe -c "import sentencepiece, rapidocr_onnxruntime" >nul 2>nul
if errorlevel 1 (
  echo Instalando o que falta ^(so na primeira vez^)...
  uv pip install --python .venv\Scripts\python.exe "sentencepiece>=0.2" "rapidocr-onnxruntime==1.4.4"
)
echo Abrindo o Rygen no navegador... ^(nao feche esta janela^)
.venv\Scripts\python.exe app.py
pause

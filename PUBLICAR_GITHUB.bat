@echo off
setlocal
title Publicar o Rygen no GitHub
cd /d "%~dp0"
set "REPO=https://github.com/juanfsouza/Rygen.git"

where git >nul 2>nul
if errorlevel 1 goto semgit

if exist .git goto temgit
git init
if errorlevel 1 goto erro
git symbolic-ref HEAD refs/heads/main
git remote add origin %REPO%
:temgit

git config core.autocrlf false
git add -A
if errorlevel 1 goto erro

echo.
echo Arquivos que vao para o GitHub:
git ls-files
echo.
echo Confira a lista. O repositorio e publico: qualquer pessoa pode ver.
echo Para cancelar, feche a janela.
pause

git diff --cached --quiet
if not errorlevel 1 goto enviar
git -c user.name=juanfsouza -c user.email=juanfsouza@users.noreply.github.com commit -q -m "Atualiza o Rygen"
if errorlevel 1 goto erro

:enviar
echo.
echo Enviando... Se abrir uma janela do GitHub, entre na sua conta.
git push -u origin main
if errorlevel 1 goto erro

echo.
echo PRONTO! Veja em https://github.com/juanfsouza/Rygen
pause
exit /b 0

:semgit
echo.
echo Falta o Git neste PC.
echo Baixe em https://git-scm.com/download/win, instale e abra este arquivo de novo.
pause
exit /b 1

:erro
echo.
echo Nao deu certo. Tire um print desta janela.
pause
exit /b 1

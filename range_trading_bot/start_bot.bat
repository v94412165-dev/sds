@echo off
title Range Trading Bot
color 0A

echo.
echo  ==========================================
echo   Range Trading Bot + Dashboard
echo  ==========================================
echo.

:: Переходим в папку скрипта
cd /d "%~dp0"

:: Проверяем Python
python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python не найден! Установите Python и добавьте в PATH.
    pause
    exit /b 1
)

:: Убиваем старые процессы на порту 3900 если есть
for /f "tokens=5" %%a in ('netstat -aon 2^>nul ^| findstr ":3900"') do (
    taskkill /PID %%a /F >nul 2>&1
)

echo  [OK] Запускаем дашборд и бот...
echo  [OK] Дашборд будет доступен на: http://localhost:3900
echo.

:: Открываем браузер через 5 секунд
start "" cmd /c "timeout /t 5 >nul && start http://localhost:3900"

:: Запускаем dashboard.py (он сам запускает бота внутри)
python dashboard.py

echo.
echo  [INFO] Бот остановлен.
pause

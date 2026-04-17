@echo off
TITLE LexiCore Legal RAG Platform v3.0
echo.
echo  =============================================
echo        LexiCore Legal RAG Platform v3.0
echo    Multi-Model AI + Offline RAG + Auth + Monitoring
echo  =============================================
echo.

set BASE_DIR=%~dp0
cd /d %BASE_DIR%

:: -------------------------------------------------------
:: Step 1: Ensure virtual environment exists
:: -------------------------------------------------------
if not exist "venv\Scripts\python.exe" (
    echo [SETUP] Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv. Is Python installed?
        pause
        exit /b 1
    )
)

:: -------------------------------------------------------
:: Step 2: Install core dependencies
:: -------------------------------------------------------
echo [1/5] Installing core dependencies...
venv\Scripts\python.exe -m pip install --upgrade pip -q
venv\Scripts\python.exe -m pip install fastapi "uvicorn[standard]" pydantic pydantic-settings python-dotenv openai httpx -q

:: -------------------------------------------------------
:: Step 3: Find available ports
:: -------------------------------------------------------
set FRONTEND_PORT=4005
set BACKEND_PORT=8000

echo.
echo [INFO] Backend port:  %BACKEND_PORT%
echo [INFO] Frontend port: %FRONTEND_PORT%
echo.

:: -------------------------------------------------------
:: Step 4: Launch services
:: -------------------------------------------------------
echo [2/5] Starting Backend (Port %BACKEND_PORT%)...
start "LexiCore-Backend" cmd /k "title LexiCore-Backend [Port %BACKEND_PORT%] && cd /d %BASE_DIR% && set PYTHONPATH=%BASE_DIR% && venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port %BACKEND_PORT%"

echo [3/5] Starting Frontend (Port %FRONTEND_PORT%)...
start "LexiCore-Frontend" cmd /k "title LexiCore-Frontend [Port %FRONTEND_PORT%] && cd /d %BASE_DIR% && venv\Scripts\python.exe -m http.server %FRONTEND_PORT% --directory frontend"

echo [4/5] Waiting for services to initialize...
timeout /t 6 /nobreak > nul

echo [5/5] Opening browser...
start http://localhost:%FRONTEND_PORT%

echo.
echo  =============================================
echo   LexiCore v3.0 is running!
echo.
echo   Frontend: http://localhost:%FRONTEND_PORT%
echo   Backend:  http://localhost:%BACKEND_PORT%
echo   API Docs: http://localhost:%BACKEND_PORT%/docs
echo.
echo   Default login: admin / lexicore2024
echo.
echo   AI Model Setup (optional):
echo     set OPENAI_API_KEY=sk-xxx     (for GPT-4o)
echo     set DEEPSEEK_API_KEY=sk-xxx   (for DeepSeek)
echo     ollama serve                   (for local models)
echo.
echo   Cloud Vector DB Setup (optional Phase 2):
echo     set PINECONE_API_KEY=pc-xxx   (Connects to Serverless DB)
echo.
echo   Keep the other windows open while using.
echo  =============================================
echo.
pause

import subprocess
import sys
import os
import time

def run_command(command, description):
    print(f"\n>>> {description}...")
    try:
        subprocess.run(command, check=True, shell=True)
    except subprocess.CalledProcessError as e:
        print(f"FAILED: {description}")
        sys.exit(1)

def main():
    print("==================================================")
    print("🏙️  Smart City Benchmark - First Time Setup")
    print("==================================================\n")

    # 1. Create Virtual Environment
    if not os.path.exists("venv"):
        run_command(f'"{sys.executable}" -m venv venv', "Creating virtual environment")
    else:
        print(">>> Virtual environment already exists. Skipping creation.")

    # 2. Install Requirements
    # On Windows, we use venv\Scripts\python
    python_path = os.path.join("venv", "Scripts", "python.exe")
    pip_path = os.path.join("venv", "Scripts", "pip.exe")
    
    run_command(f'"{pip_path}" install --upgrade pip', "Upgrading pip")
    run_command(f'"{pip_path}" install -r requirements.txt', "Installing requirements")

    # 3. Pull Ollama Models
    # Requires Ollama to be installed and running
    models = ["phi3:mini", "mistral:7b-instruct-q4_0", "tinyllama"]
    for model in models:
        run_command(f'ollama pull {model}', f"Pulling Ollama model: {model}")

    # 4. Launch Application
    print("\n>>> Launching Smart City AI Assistant...")
    print(">>> Note: This will start both the Backend (FastAPI) and the Frontend (Streamlit).")
    
    # Run backend in a separate terminal OR as a background process
    # For a one-click experience, we'll use Popen for backend
    backend_script = os.path.join("backend", "main.py")
    frontend_script = os.path.join("app", "streamlit_app.py")
    streamlit_path = os.path.join("venv", "Scripts", "streamlit.exe")

    print("\n[STEP 1/2] Starting Backend API...")
    backend_proc = subprocess.Popen([python_path, backend_script])
    
    time.sleep(3) # Give backend time to bind to port 8000
    
    print("[STEP 2/2] Starting Streamlit Frontend...")
    try:
        subprocess.run([streamlit_path, "run", frontend_script], check=True)
    except KeyboardInterrupt:
        print("\nStopping application...")
    finally:
        backend_proc.terminate()
        print("Goodbye!")

if __name__ == "__main__":
    main()

import subprocess
import os
import sys
import time

def main():
    print("==================================================")
    print("🏙️  Smart City Benchmark - Launcher")
    print("==================================================\n")

    python_path = os.path.join("venv", "Scripts", "python.exe")
    streamlit_path = os.path.join("venv", "Scripts", "streamlit.exe")
    backend_script = os.path.join("backend", "main.py")
    frontend_script = os.path.join("app", "streamlit_app.py")

    if not os.path.exists(python_path):
        print("❌ Error: Virtual environment not found.")
        print("Please run 'python first_time_run.py' first to set up the environment.")
        sys.exit(1)

    print(">>> Launching Backend and Frontend...")

    try:
        # Start Backend
        print("[1/2] Starting Backend API (FastAPI)...")
        backend_proc = subprocess.Popen([python_path, backend_script])
        
        # Buffer for backend startup
        time.sleep(2)
        
        # Start Frontend
        print("[2/2] Starting Streamlit Frontend...")
        subprocess.run([streamlit_path, "run", frontend_script], check=True)
        
    except KeyboardInterrupt:
        print("\n>>> Closing applications...")
    finally:
        if 'backend_proc' in locals():
            backend_proc.terminate()
        print("Done.")

if __name__ == "__main__":
    main()

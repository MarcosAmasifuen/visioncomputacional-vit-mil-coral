import os
import sys
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
APP_PATH = os.path.join(PROJECT_ROOT, "app", "dashboard_coral.py")

if __name__ == "__main__":
    cmd = [sys.executable, "-m", "streamlit", "run", APP_PATH, "--server.headless=false"]
    subprocess.run(cmd, check=False)
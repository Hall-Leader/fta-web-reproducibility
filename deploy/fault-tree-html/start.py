"""Install bundled wheels into a local virtualenv, then start Waitress."""

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENTRY = "server_prod.py"


def main():
    systems = {"win32": "windows-x64", "linux": "linux-x64"}
    if (sys.version_info[:2] != (3, 12) or platform.python_implementation() != "CPython"
            or sys.maxsize < 2**32 or platform.machine().lower() not in ("amd64", "x86_64")
            or sys.platform not in systems):
        raise SystemExit("Requires 64-bit CPython 3.12 on Windows or Linux x86-64.")

    wheelhouse = ROOT / "wheels" / systems[sys.platform]
    requirements = wheelhouse / "requirements.txt"
    venv = ROOT / ".venv"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    marker = venv / ".installed-lock"
    lock_hash = hashlib.sha256(requirements.read_bytes()).hexdigest()
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    if not marker.is_file() or marker.read_text(encoding="ascii").strip() != lock_hash:
        subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                        "--no-index", "--find-links", str(wheelhouse), "-r", str(requirements)],
                       check=True)
        marker.write_text(lock_hash, encoding="ascii")

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if ENTRY == "server_prod.py":
        env.setdefault("FTA_OFFLINE", "1")
    return subprocess.call([str(python), "-u", str(ROOT / ENTRY)], cwd=ROOT, env=env)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Setup failed (exit {exc.returncode}). See the README and log above.")

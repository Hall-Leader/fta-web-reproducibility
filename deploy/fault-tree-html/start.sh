#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
if [ "$#" -gt 0 ]; then
    exec "$1" start.py
fi
if command -v python3.12 >/dev/null 2>&1; then
    exec python3.12 start.py
fi
exec python3 start.py

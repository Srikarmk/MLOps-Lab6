#!/usr/bin/env bash
# Runs the whole lab end to end:
#   find Python 3.10-3.13 -> .venv + pinned packages -> tests -> the report -> calibration -> the day-by-day
#   stream (stored in an Evidently workspace) -> drift against the model's quality -> real drift over time (Elec2)
#
#   ./run_lab.sh            the full lab (about 10 minutes after the install, plugged in)
#   ./run_lab.sh --quick    a short version of everything (about 4 minutes after the install)
#
# Override the Python used to create .venv with PYTHON=/path/to/python3.12
set -euo pipefail
cd "$(dirname "$0")"

QUICK=()
for arg in "$@"; do
    case "$arg" in
        --quick) QUICK=(--quick) ;;
        *) echo "Unknown option: $arg (use --quick)" >&2; exit 1 ;;
    esac
done

step() { printf '\n==> %s\n' "$*"; }

supported() {  # Evidently 0.7.23 needs Python 3.10 or newer; the lab is tested on 3.12
    "$1" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' 2>/dev/null
}

if [ ! -x .venv/bin/python ]; then
    step "Creating .venv"
    PY="${PYTHON:-}"
    if [ -z "$PY" ]; then
        for candidate in python3.12 python3.13 python3.11 python3.10 python3; do
            if command -v "$candidate" >/dev/null && supported "$(command -v "$candidate")"; then
                PY="$(command -v "$candidate")"
                break
            fi
        done
    fi
    if [ -z "$PY" ] || ! supported "$PY"; then
        echo "Python 3.10 to 3.13 is needed." >&2
        echo "Install Python 3.12 (see the README), or point PYTHON at one: PYTHON=/path/to/python3.12 ./run_lab.sh" >&2
        exit 1
    fi
    echo "Using $PY ($("$PY" --version))"
    "$PY" -m venv .venv
fi

step "Installing the pinned packages (the first time takes a few minutes)"
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
.venv/bin/python -c "import sys, evidently, pandas, sklearn; print(f'Python {sys.version.split()[0]}, Evidently {evidently.__version__}, pandas {pandas.__version__}, scikit-learn {sklearn.__version__}')"

step "Tests"
.venv/bin/python -m pytest -q

step "The report: train the model, compare production with the held-out reference"
.venv/bin/python -m monitoring

step "Calibrate the drift check: false alarms and drift caught, by batch size"
.venv/bin/python -m monitoring.calibrate ${QUICK[@]+"${QUICK[@]}"}

step "Monitor the model day by day (stored in the Evidently workspace in workspace/)"
.venv/bin/python -m monitoring.stream ${QUICK[@]+"${QUICK[@]}"}

step "Does drift mean the model got worse?"
.venv/bin/python -m monitoring.impact ${QUICK[@]+"${QUICK[@]}"}

step "Real drift over time: the Elec2 electricity market, month by month (also stored in workspace/)"
.venv/bin/python -m monitoring.real ${QUICK[@]+"${QUICK[@]}"}

step "Done"
echo "Each run's results are in runs/. Browse the stored days in Evidently's interface with:"
echo "  .venv/bin/evidently ui --workspace workspace     then open http://localhost:8000"

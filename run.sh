#!/bin/bash
set -e

CMD=$1

if [ "$CMD" == "setup" ]; then
    echo "Setting up environment..."
    if [ ! -d ".venv" ]; then
        python3 -m venv .venv
    fi
    source .venv/bin/activate
    pip install -r requirements.txt
    
    echo "Attempting to install SAM 2 (this may fail on low-disk systems)..."
    pip install git+https://github.com/facebookresearch/segment-anything-2.git || {
        echo "WARNING: SAM 2 installation failed (likely due to disk space)."
        echo "Continuing setup. The system will use the Fallback Detector (Motion-based)."
    }
    echo "Setup complete."

elif [ "$CMD" == "start" ]; then
    
    if [ ! -d ".venv" ]; then
        echo "Virtual environment not found. Running setup..."
        ./$0 setup
    fi
    
    source .venv/bin/activate
    python3 code/main.py

else
    echo "Usage: ./run.sh [setup|start]"
fi

#!/bin/bash
# Create the conda environment "MindPilot" and install requirements.txt into it.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

conda create -n MindPilot -c conda-forge --override-channels python=3.10 pip -y
conda run --no-capture-output -n MindPilot python -m pip install -r requirements.txt

echo
echo "Environment 'MindPilot' is ready. Activate it with: conda activate MindPilot"

#!/bin/bash
# Source this file to set up package paths, authenticate WandB, and verify GPU
# Usage: source env.sh

# ==============================================================================
# 1. Project paths
# ==============================================================================
MathRL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOCAL_PACKAGES="$MathRL_DIR/.local"
export PYTHONUSERBASE="$LOCAL_PACKAGES"
export PATH="$LOCAL_PACKAGES/bin:$PATH"

# ==============================================================================
# 2. WandB authentication
# ==============================================================================
CRED_FILE="$MathRL_DIR/.wandb/credentials"
PROJ_FILE="$MathRL_DIR/.wandb/project"

if [ -f "$CRED_FILE" ]; then
    API_KEY=$(cat "$CRED_FILE")
    if [ "$API_KEY" = "your_wandb_api_key" ]; then
        echo "Error: Please update $CRED_FILE with your actual WandB API key"
        return 1 2>/dev/null || exit 1
    fi
    export WANDB_API_KEY="$API_KEY"
    wandb login "$API_KEY" 2>/dev/null
    echo "✓ WandB authenticated"
fi

if [ -f "$PROJ_FILE" ]; then
    export WANDB_PROJECT=$(cat "$PROJ_FILE")
    echo "✓ WandB project: $WANDB_PROJECT"
fi

# ==============================================================================
# 3. GPU verification
# ==============================================================================
python3 -c "
import torch
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f'✓ GPU: {name} ({mem:.1f} GB)')
else:
    print('✗ No GPU detected')
" 2>/dev/null

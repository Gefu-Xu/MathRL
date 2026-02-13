#!/bin/bash
# One-time setup: Install ML packages to local directory
# Usage: bash setup.sh

set -e

# ==============================================================================
# 1. Project paths
# ==============================================================================
MathRL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOCAL_PACKAGES="$MathRL_DIR/.local"
export PYTHONUSERBASE="$LOCAL_PACKAGES"
export PATH="$LOCAL_PACKAGES/bin:$PATH"

# ==============================================================================
# 2. Package definitions
# ==============================================================================
# Package names (for existence check)
REQUIRED_PACKAGES="transformers datasets peft trl accelerate matplotlib wandb"

# Package versions (for installation)
PACKAGES=(
    "transformers==4.57.1"
    "datasets==4.4.1"
    "peft==0.17.1"
    "trl==0.25.0"
    "accelerate==1.11.0"
    "matplotlib==3.10.7"
    "wandb==0.22.3"
    "flash-attn==2.8.3"
)

# ==============================================================================
# 3. Install packages (if missing)
# ==============================================================================
check_packages_exist() {
    python3 -c "
import importlib.util
packages = '$REQUIRED_PACKAGES'.split()
exit(1 if any(not importlib.util.find_spec(p) for p in packages) else 0)
" 2>/dev/null
}

echo "Checking ML packages..."

if check_packages_exist; then
    echo "✓ Packages already installed"
else
    echo "Installing packages to $LOCAL_PACKAGES ..."
    for pkg in "${PACKAGES[@]}"; do
        echo "  Installing $pkg ..."
        python3 -m pip install --user -q "$pkg" --no-build-isolation
    done
    echo "✓ Packages installed"
fi

echo "Setup complete!"

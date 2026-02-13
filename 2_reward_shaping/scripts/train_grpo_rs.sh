#!/bin/bash

echo "=================================="
echo "Training GRPO (Reward Shaping)"
echo "=================================="

# Create outputs directory if not exists
mkdir -p outputs

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="outputs/train_grpo_rs_${TIMESTAMP}.log"

# Run env setup and training in the same nohup subprocess
nohup bash -c "source ../../env.sh && python train_grpo_rs.py" > $LOG_FILE 2>&1 &

echo "Training GRPO (Reward Shaping) started."
echo "Monitor with: tail -f $LOG_FILE"

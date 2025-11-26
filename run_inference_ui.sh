#!/bin/bash
# Launcher script for Vtontaset Inference UI

# Activate virtual environment if it exists
if [ -d "Vtonn" ]; then
    source Vtonn/activate
elif [ -d "venv/bin" ]; then
    source venv/bin/activate
fi

# Run the UI
python app_inference.py \
    --data_root_path /home/aura/VITON-HD \
    --output_dir /home/aura/Vtonsource/demo/output \
    --mixed_precision bf16 \
    --allow_tf32

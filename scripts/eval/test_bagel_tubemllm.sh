#!/bin/bash


export PYTHONPATH=${PYTHONPATH}:$(pwd)  # Add current project folder to python PATH

export CUDA_VISIBLE_DEVICES=""

OUTPUT=""
MODEL=""

python the_script_to_run.py \
    --output_dir $OUTPUT \
    --metadata_file "" \
    --max_latent_size 64 \
    --model-path $MODEL \
    --inject-lora
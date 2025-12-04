#!/bin/bash
export PYTHONPATH=${PYTHONPATH}:$(pwd)

python token_counting.py \
    --tokenizer_path /home/lyyu/models/BAGEL-7B-MoT \
    --src_folder /home/lyyu/data/TubeMLLM_dataset_dev \
    --desc_file singleturn_bin_skel_generation_20251126.json \
    --add_prompt \
    --add_vae
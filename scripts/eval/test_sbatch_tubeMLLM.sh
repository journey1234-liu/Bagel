#!/bin/bash

#SBATCH -J tmllm_wlora_test
#SBATCH --partition gmai
#SBATCH --gres gpu:8
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 64
#SBATCH -o logs_test_nointerm.log
#SBATCH -e errs_test_nointerm.err

set -x
# ADDED environment variables
export PYTHONPATH=${PYTHONPATH}:$(pwd)  # Add current project folder to python PATH
export TORCHELASTIC_ERROR_FILE="results/torch_elastic_err_log.json"
MASTER_ADDR=$(sinfo -Nh -n $SLURM_NODELIST | head -n 1 | awk '{print $1}')
MASTER_PORT=25900

echo "MASTER_ADDR=$MASTER_ADDR"
# export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

OUTPUT=""
MODEL=""

srun python the_script_to_run.py \
    --output_dir $OUTPUT \
    --metadata_file "" \
    --max_latent_size 64 \
    --model-path $MODEL \
    --inject-lora \
    --lora_r 256 \
    --lora_alpha 256 \
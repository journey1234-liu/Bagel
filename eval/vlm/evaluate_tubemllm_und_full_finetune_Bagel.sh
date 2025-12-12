#!/bin/bash

#SBATCH -J tmllm_und_test
#SBATCH --partition gmai
#SBATCH --gres gpu:8
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 64
#SBATCH -o results/logs_UndTest.log
#SBATCH -e results/errs_UndTest.err

set -x
# ADDED environment variables
export PYTHONPATH=""  # Add current project folder to python PATH
export TORCHELASTIC_ERROR_FILE="results/torch_elastic_err_log.json"
MASTER_ADDR=$(sinfo -Nh -n $SLURM_NODELIST | head -n 1 | awk '{print $1}')
MASTER_PORT=25900

echo "MASTER_ADDR=$MASTER_ADDR"

# Directory of the full fine-tuned model
TUNED_MODEL_PATH=""

srun python the_script_to_run.py \
    --out_dir "" \
    --jsonl_file "" \
    --model-path $TUNED_MODEL_PATH \
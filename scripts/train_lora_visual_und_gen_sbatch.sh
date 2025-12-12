#!/bin/bash

#SBATCH -J tmllm_r256
#SBATCH --partition gmai
#SBATCH --gres gpu:8
#SBATCH --nodes 2
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 64
#SBATCH -o results/logs_UndGen_test.log
#SBATCH -e results/errs_UndGen_test.err

set -x

# ADDED environment variables
export PYTHONPATH=${PYTHONPATH}:$(pwd)
# export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS="1"
# export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export CUDA_LAUNCH_BLOCKING="1"
export TORCHELASTIC_ERROR_FILE="results/torch_elastic_err_log.json"
MASTER_ADDR=$(sinfo -Nh -n $SLURM_NODELIST | head -n 1 | awk '{print $1}')
MASTER_PORT=25900
CKPT_LOG_DIR=""

echo "MASTER_ADDR=$MASTER_ADDR"

# python -m bitsandbytes

# replace the variables with your own
srun torchrun \
  --nnodes=2 \
  --nproc_per_node=8 \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_backend="c10d" \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  train/pretrain_unified_navit_wLoRA_noEMA.py \
  --num_replicate 1 \
  --num_shard 16 \
  --cpu_offload True \
  --dataset_config_file "" \
  --layer_module Qwen2MoTDecoderLayer \
  --model_path "" \
  --auto_resume False \
  --resume_from "" \
  --resume-model-only True \
  --finetune-from-ema True \
  --finetune_from_hf True \
  --freeze_vae True \
  --freeze_llm True \
  --freeze_vit True \
  --use_flex False \
  --results_dir $CKPT_LOG_DIR/logs \
  --checkpoint_dir $CKPT_LOG_DIR/ckpts/tubemllm_und_gen_r_256_a_256_qkvo_bridge \
  --wandb_name tubemllm_und_gen_r_256_a_256_qkvo_bridge \
  --wandb_offline True \
  --lr 2e-5 \
  --lr_scheduler constant \
  --warmup_steps 500 \
  --total_steps 1500 \
  --lora_r 256 \
  --lora_alpha 256 \
  --mse_weight 1.0 \
  --ce_weight 1.0 \
  --log_every 1 \
  --save_every 500 \
  --max_latent_size 64  \
  --max_num_tokens 18000 \
  --expected_num_tokens 15000 \
  --max_num_tokens_per_sample 15000 \
  --num_workers 1 # use small num_workers since the num_used_data (10) are not enough to split
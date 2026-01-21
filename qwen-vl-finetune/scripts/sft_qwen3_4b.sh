#!/bin/bash

# Distributed training configuration
NPROC_PER_NODE=$(nvidia-smi --list-gpus | wc -l)
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}

# DeepSpeed configuration
deepspeed=./scripts/zero2.json

# Model configuration
llm=/home/ldl/geo_vla/Qwen3-VL-4B-Instruct
# llm=/home/ldl/geo_vla/Qwen3-VL-4B-Instruct_new_token
# llm=/home/ldl/geo_vla/Qwen3-VL-4B-Instruct_coord_tokens


# Training hyperparameters
lr=1e-5
batch_size=1
grad_accum_steps=4
num_train_epochs=3

# Training entry point
entry_file=qwenvl/train/train_qwen.py

# Parameter name
param_name=3_4b_${num_train_epochs}e_${batch_size}ba_${grad_accum_steps}gb_${lr}lr_wost

# Dataset configuration (replace with public dataset names)
datasets="test_img"
datasets="gmap_routes_shanghai"
# datasets="gmap_desc_shanghai"

# Output configuration
run_name="qwen3vl_sft_${param_name}_$(date +%Y%m%d_%H%M%S)"
output_dir=./outputs/output_${run_name}

# Save config to output dir
mkdir -p ${output_dir}
cp $0 ${output_dir}/

# Log file
timestamp=$(date +%Y%m%d_%H%M%S)
log_file=logs/train_log_$(hostname)_${run_name}.txt

# Training arguments
args="
    --lora_enable False \
    --deepspeed ${deepspeed} \
    --model_name_or_path "${llm}" \
    --dataset_use ${datasets} \
    --data_flatten True \
    --tune_mm_vision False \
    --tune_mm_mlp True \
    --tune_mm_llm True \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs ${num_train_epochs} \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size $((batch_size*2)) \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 50176 \
    --min_pixels 784 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --report_to wandb"

# Launch training
torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args} 2>&1 | tee ${log_file}

# Copy log to output dir
cp "${log_file}" "${output_dir}/"  # 双引号强制变量作为整体解析，忽略其中的 - 等特殊字符
export NCCL_DEBUG=INFO                  # For detailed logs — crucial for debugging
# export NCCL_DEBUG_SUBSYS=ALL
# export TORCH_NCCL_BLOCKING_WAIT=1       # Makes collectives synchronous (easier to spot hangs)
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_IB_DISABLE=1                # Disable InfiniBand if single-node (common in AutoDL)
# export DEEPSPEED_TIMEOUT=10800          # 3 hours — increase if your video batches are huge
# export NCCL_TIMEOUT=10800

JSON_FOLDER="/root/autodl-tmp/datasets/sga/pretrain/train_json"
IMAGE_FOLDER="/root/autodl-tmp/datasets/sga/pretrain"
VIDEO_FOLDER="/root/autodl-tmp/datasets/sga/pretrain"
cd /root/autodl-tmp/projects/Video-LLaVA

HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1 deepspeed videollava/train/train_mem.py \
    --lora_enable True --lora_r 64 --lora_alpha 128 --mm_projector_lr 2e-5 \
    --model_name_or_path ./cache_dir/Qwen3-0.6B \
    --version qwen \
    --data_path ${JSON_FOLDER}/llava_image_tune_.json ${JSON_FOLDER}/nlp_tune.json \
    --image_folder ${IMAGE_FOLDER} \
    --image_tower ./cache_dir/LanguageBind_Image \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir ./checkpoints/videollavaqwen-6e-1b-lora \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 50000 \
    --save_total_limit 1 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 100 \
    --tf32 True \
    --model_max_length 2048  --tokenizer_model_max_length 1024 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to tensorboard \
    --cache_dir "./cache_dir" \
    --deepspeed ./scripts/zero2_offload.json \

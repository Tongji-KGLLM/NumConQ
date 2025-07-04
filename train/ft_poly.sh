rm /data/wys/TS-Retriever-main/train/contriever/checkpoint/experiments/poly/pytorch_model.bin
dataset_size=16000
total_steps=$((dataset_size * 10 / 64))

python /data/wff/project/RAG_dataset/contriever/finetuning_poly.py \
        --model_path /data/wff/hf_cache/contriever/ \
        --eval_data /data/wys/TS-Retriever-main/train/dataset/sft/contriever_finetune_eval_v3.jsonl \
        --train_data /data/wys/TS-Retriever-main/train/dataset/sft \
        --save_freq 5000 \
        --eval_freq 10 \
        --random_init false \
        --total_steps $total_steps \
        --negative_ctxs 1

#mv /data/wff/project/RAG_dataset/contriever/checkpoint/my_experiments/models/pytorch_model.bin /data/wff/project/RAG_dataset/contriever/checkpoint/my_experiments/models/pytorch_model_$dataset_size.bin

# rm /data/wff/project/RAG_dataset/contriever/checkpoint/my_experiments_frozen/models/pytorch_model.bin

# python /data/wff/project/RAG_dataset/contriever/finetuning_lora.py \
#         --model_path /data/wff/hf_cache/contriever-msmarco \
#         --eval_data /data/wff/project/RAG_dataset/contriever/dataset/contriever_finetune_eval_v3.jsonl \
#         --train_data /data/wff/project/RAG_dataset/contriever/dataset/contriever_finetune_dataset.jsonl \
#         --save_freq 5000 \
#         --eval_freq 100 \
#         --random_init false \
#         --total_steps 1500 \
#         --negative_ctxs 1
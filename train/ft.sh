# 训练后的pytorch_model.bin保存目录, 训练后只保存pytorch_model.bin
# 要使用test数据集评估效果，可以复制../contriever/目录的内容，将其中的pytorch_model.bin替换为训练后的pytorch_model.bin
# rm -r ./checkpoint/my_experiments/models
dataset_size=3968
# 这个total_steps是训练10个epoch, batchsize大小为64

total_steps=$((dataset_size * 10 / 64))
# 其他设置在src.options里,可以先不改其他设置
python ./finetuning.py \
        --model_path ../contriever/ \
        --eval_data ./dataset/hybrid/val.jsonl  \
        --train_data ./dataset/hybrid/val.jsonl \
        --save_freq 5000 \
        --eval_freq 100 \
        --random_init false \
        --total_steps $total_steps \
        --negative_ctxs 0

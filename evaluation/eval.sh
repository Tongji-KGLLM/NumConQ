embed_model_query="HybridDigitContrieverV2"
embed_model_doc="HybridDigitContrieverV2"
query_embed_save_dir="./temp_embed_files/numcial_constraint_v9/query"
doc_embed_save_dir="./temp_embed_files/numcial_constraint_v9/docs"

# 定义要处理的目录列表
#datasets=("diabetes_data" "imdb_data" "league_data" "qs_data" "olympic_data")
datasets=("all_data")
#mkdir -p "${doc_embed_save_dir}"

python embed_doc.py \
    "${doc_embed_save_dir}/${embed_model_doc}_embed_doc" \
    "/data/wys/TS-Retriever-main/evaluation/data/numcial_constraint_v9/doc.json" \
    "${embed_model_doc}"


process_query() {
    local dataset=$1
    local query_file="./data/numcial_constraint_v9/${dataset}/test/query.json"
    local save_dir="${query_embed_save_dir}/${dataset}"

    # 创建保存目录（如果不存在）
    mkdir -p "${save_dir}"

    # 执行嵌入生成
    python embed_query.py \
        "${save_dir}" \
        "${query_file}" \
        "${embed_model_query}"
}

# 定义处理函数
process_expriment() {
    local dataset=$1
    local query_file="./data/numcial_constraint_v9/${dataset}/test/query.json"
    local dataset_query_embed_save_dir="${query_embed_save_dir}/${dataset}"
    local result_save_dir="./data/numcial_constraint_v9/result/${dataset}"

    # 创建保存目录（如果不存在）
    mkdir -p "${result_save_dir}"

    # 执行实验
    python experiment.py \
        "${embed_model_query}" \
        "${embed_model_doc}" \
        "${dataset_query_embed_save_dir}" \
        "${doc_embed_save_dir}/${embed_model_doc}_embed_doc"\
        "${result_save_dir}"
}


# 循环处理每个数据集
for dataset in "${datasets[@]}"; do
    echo "Processing ${dataset}..."
    if [ "${dataset}" = "olympic_data" ]; then
        process_query "${dataset}"
        echo "pass"
    else
        process_query "${dataset}"
        echo "pass"
    fi
    process_expriment "${dataset}"
done

echo "All datasets processed."
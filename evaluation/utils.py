from content_memory import MemoryBuffer, OpenaiEmbedder, ContrieverEmbedder, JinaaiEmbedder,TasbEmbedder, LoraContrieverEmbedder, RouterDualEncoderRetriever, BGEM3Embedder, DPRQueryEmbedder, DPRDocEmbedder, DigitContrieverEmbedder, WoDigitContrieverEmbedder, HybridDigitContrieverEmbedder
import json
import matplotlib.pyplot as plt
import numpy as np

def read_jsonl(file_path):
    with open(file_path, 'r') as file:
        return [json.loads(line) for line in file]

def read_json(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data
    
def save_json(data, filepath):
    with open(filepath,'w') as f:
        json.dump(data, f, indent = 4, ensure_ascii=False)

def load_experiment_doc(save_dir_path):
    memory_buffer = MemoryBuffer(file_path=save_dir_path)
    memory_buffer.load_memory_from_binary()
    return memory_buffer

def load_query_file(query_file):
    return read_json(query_file)


def get_metric_at_k(k, true_items, predicted_items):
    if k <= 0:
        raise ValueError("k must be a positive integer within the range of predicted items")
    if k > len(predicted_items):
        predicted_top_k = predicted_items[:]
    else:
        predicted_top_k = predicted_items[:k]
    predicted_top_k = [item.lower() for item in predicted_top_k]

    true_items = [item.lower() for item in true_items]
    true_items = list(set(true_items))
    predicted_top_k = list(set(predicted_top_k))

    hits = sum(1 for item in predicted_top_k if item in true_items)
    precision_at_k = min(hits / k, 1)
    recall_at_k = hits / len(true_items) if true_items else 0

    return precision_at_k, recall_at_k

def get_R_precision(true_items, predicted_items):
    # 将列表中的项转换为小写并去重
    true_items = list(set([item.lower() for item in true_items]))
    predicted_items = [item.lower() for item in predicted_items]

    # r 是真实项的数量
    r = len(true_items)

    # 取前 r 个预测项
    predicted_top_R = predicted_items[:r]

    # 计算命中数
    hits = sum(1 for item in predicted_top_R if item in true_items)

    # 计算 R-Precision
    R_precision = hits / r if r > 0 else 0.0

    return R_precision

def get_hit_list(true_items, predicted_items):
    # 将真实项和预测项转换为小写并去重
    true_items = set([item.lower() for item in true_items])
    predicted_items = [item.lower() for item in predicted_items]

    # 生成命中列表，1表示命中，0表示未命中
    hit_list = [1 if item in true_items else 0 for item in predicted_items]

    return hit_list

def load_embed_model_by_name(embed_model_name):
    # embed_model_name_with_kwargs = {
    #     "contriever": {"model_name_or_path":"./models/contriever"},
    #     "Tscontriever_with_differ_dataset": {"model_name_or_path":"./models/differ_sizes/contriever_256"},
    #     "Tscontriever": {"model_name_or_path":"./models/Tscontriever"},
    #     "Tscontriever_query_only": {"model_name_or_path": "./models/Tscontriever_query_only"},
    #     "openai": {"api_base": None, "api_key": None},
    #     "Tscontriever_query_only_lora": {"model_name_or_path":"./models/Tscontriever", "lora_model_path": "./models/Tscontriever_query_only_lora"},
    #     "jinaai": {"model_name_or_path": "jinaai/jina-embeddings-v2-base-en"},
    #     "tasb": {"model_name_or_path": "sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco"},
    #     "Tscontriever_with_router": {"router_state_dict_path": "./models/router/model_state_dict.pth"}
    #     }
    embed_model_name_with_kwargs = {
        "contriever": {"model_name_or_path":"./contriever"},
        "OriginalDigitContriever": {"model_name_or_path": './contriever_5domain_new'},
        "OriginalDigitContriever_1_9": {"model_name_or_path": './contriever_5domain_1.9'},
        "NaturalDigitContriever": {"model_name_or_path": './contriever_5domain_natural_new'},
        "NaturalDigitContriever_1_9": {"model_name_or_path": './contriever_5domain_natural_1.9'},
        "HybridDigitContriever": {"model_name_or_path": './contriever_5domain_hybrid_new'},
        "HybridDigitContrieverV2": {"model_name_or_path": './contriever_5domain_hybrid_v2'},
        "NaturalContriever":  {"model_name_or_path":"./contriever"},
        "WoDigitContriever": {"model_name_or_path": './contriever_5domain_new'},
        "bge_m3":{"model_name_or_path":"./bge_m3"},
        "openai": {"api_base": None, "api_key": None},
        "jinaai": {"model_name_or_path": "./jina-embeddings-v2-base-en"},
        "tasb": {"model_name_or_path": "./tas_b"},
        'dpr_q': {"model_name_or_path":"./dpr/dpr/dpr_q"},
        'dpr_d': {"model_name_or_path":"./dpr/dpr/dpr_ctx"}
    }
    if embed_model_name == "contriever":
        embed_model = ContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "Tscontriever_with_differ_dataset":
        embed_model = ContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "contriever_multi_constraint":
        embed_model = ContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "Tscontriever":
        embed_model = ContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "NaturalDigitContriever":
        embed_model = DigitContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "NaturalDigitContriever_1_9":
        embed_model = DigitContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "NaturalContriever":
        embed_model = DigitContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "HybridDigitContriever":
        embed_model = HybridDigitContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "HybridDigitContrieverV2":
        embed_model = HybridDigitContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "OriginalDigitContriever":
        embed_model = ContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "OriginalDigitContriever_1_9":
        embed_model = ContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "Tscontriever_query_only":
        embed_model = ContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "WoDigitContriever":
        embed_model = WoDigitContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name.capitalize() == "openai":
        embed_model = OpenaiEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "jinaai":
        embed_model = JinaaiEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == "tasb":
        embed_model = TasbEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == 'bge_m3':
        embed_model = BGEM3Embedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == 'dpr_q':
        embed_model = DPRQueryEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == 'dpr_d':
        embed_model = DPRDocEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == 'Tscontriever_query_only_lora':
        embed_model = LoraContrieverEmbedder(**embed_model_name_with_kwargs[embed_model_name])
    elif embed_model_name == 'Tscontriever_with_router':
        doc_encoder = ContrieverEmbedder(**embed_model_name_with_kwargs['contriever'])
        ts_encoder = ContrieverEmbedder(**embed_model_name_with_kwargs['Tscontriever_query_only'])
        embed_model = RouterDualEncoderRetriever(query_encoder=ts_encoder,
                                                 passage_encoder=doc_encoder,
                                                 router_state_dict_path=embed_model_name_with_kwargs[embed_model_name]['router_state_dict_path'])
    else:
        raise ValueError(f"Not support this embed model: {embed_model_name}, you can try modifying the source code")
    return embed_model

def plot_metrics_by_task(data, k=10):
    # 创建一个字典来存储每个task_id的MAP和MAR
    task_metrics = {}

    for entry in data:
        task_id = entry.get('task_id', 'default')
        metrics_at_k = entry['metrics_at_k'][k]

        # 计算MAP和MAR
        # map_values = []
        # mar_values = []
        # for k, metric in metrics_at_k.items():
        #     map_values.append(metric['p'])
        #     mar_values.append(metric['r'])
        
        # 计算平均值
        map_avg = metrics_at_k['p']
        mar_avg = metrics_at_k['r']

        # 存储结果
        if task_id not in task_metrics:
            task_metrics[task_id] = {'map': [], 'mar': []}
        task_metrics[task_id]['map'].append(map_avg)
        task_metrics[task_id]['mar'].append(mar_avg)

    # 对task_id进行排序
    sorted_task_ids = sorted(task_metrics.keys(), key=lambda x: int(x) if x != 'default' else float('inf'))

    # 绘制图表
    fig, ax = plt.subplots(figsize=(10, 6))
    bar_width = 0.35
    index = np.arange(len(sorted_task_ids))

    # 获取排序后的MAP和MAR值
    map_values = [np.mean(task_metrics[task_id]['map']) for task_id in sorted_task_ids]
    mar_values = [np.mean(task_metrics[task_id]['mar']) for task_id in sorted_task_ids]

    # 绘制MAP
    ax.bar(index, map_values, bar_width, label='Mean Average Precision (MAP)', alpha=0.7)

    # 绘制MAR
    ax.bar(index + bar_width, mar_values, bar_width, label='Mean Average Recall (MAR)', alpha=0.7)

    # 设置图表标题和标签
    ax.set_xlabel('Task ID')
    ax.set_ylabel('Metrics')
    ax.set_title('Mean Average Precision and Recall by Task ID')
    ax.set_xticks(index + bar_width / 2)
    ax.set_xticklabels(sorted_task_ids, rotation=45)
    ax.legend()

    plt.tight_layout()
    #plt.show()
    plt.savefig("output.png")



if __name__ == '__main__':
    e = load_embed_model_by_name('Tscontriever_with_differ_dataset')
    print(e.embedding(content = 'hello, world'))

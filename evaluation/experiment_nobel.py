from utils import load_experiment_doc, load_query_file, get_metric_at_k, load_embed_model_by_name, save_json, read_json, plot_metrics_by_task, get_hit_list, get_R_precision
from content_memory import MemoryBuffer, MemoryDoc, ContrieverEmbedder
from pathlib import Path
import json
import numpy as np
import os
from tqdm import tqdm
import fire

from gensim.corpora import Dictionary
from gensim.models import TfidfModel, OkapiBM25Model
from gensim.similarities import SparseMatrixSimilarity
import numpy as np
import math

def calculate_relevant_positions(hit_list):
    relevant_positions = []
    for i, item in enumerate(hit_list):
        if item == 1:
            relevant_positions.append(i + 1)
    return relevant_positions

def calculate_AP_at_K(hit_list, K):
    """
    Calculate the Average Precision at K (AP@K)

    Parameters:
    relevant_positions (list): A list of positions where relevant results are found.
    K (int): The number of top positions to consider for AP@K calculation.

    Returns:
    float: The AP@K value.
    """
    relevant_positions = calculate_relevant_positions(hit_list)
    if not relevant_positions or K <= 0:
        return 0.0
    hits, sum_precision = 0, 0.0
    for i in range(1, K + 1):
        if i in relevant_positions:
            hits += 1
            precision_at_i = hits / i
            sum_precision += precision_at_i
    return sum_precision / min(len(relevant_positions), K)

def calculate_nDCG(hit_list, n, p):
    """
    Calculate nDCG for given relevant positions and number of actual relevant documents.

    Parameters:
    relevant_positions (list): A list of positions where relevant results are found.
    n (int): The total number of actual relevant documents.
    p (int): The number of top positions to consider for nDCG calculation.

    Returns:
    float: The nDCG value.
    """
    relevant_positions = calculate_relevant_positions(hit_list)
    def DCG(scores):
        """Helper function to calculate DCG"""
        return sum([score / math.log2(i + 2) for i, score in enumerate(scores)])

    # Calculate DCG for the actual results
    actual_scores = [1 if i + 1 in relevant_positions else 0 for i in range(p)]
    actual_DCG = DCG(actual_scores)

    # Calculate IDCG for the ideal results
    ideal_scores = [1 if i < n else 0 for i in range(p)]
    ideal_DCG = DCG(ideal_scores)

    # Handle the case when ideal DCG is zero
    return actual_DCG / ideal_DCG if ideal_DCG != 0 else 0

def eval_result(data):
    data_len = len(data)
    k_range = [1, 3, 5, 10, 20, 50, 100]
    result_recall = {
        "Mar@1": 0,
        "Mar@3": 0,
        "Mar@5": 0,
        "Mar@10": 0,
        "Mar@20": 0,
        "Mar@50": 0,
        "Mar@100":0
    }

    result_precision = {
        "Map@1": 0,
        "Map@3": 0,
        "Map@5": 0,
        "Map@10": 0,
        "Map@20": 0,
        "Map@50": 0,
        "Map@100":0
    }
    r_precisions = 0
    for d in data:
        metric = d['metrics_at_k']
        r_precision = d['r_precision']
        r_precisions += r_precision
        for k in k_range:
            result_precision[f'Map@{k}'] += metric[k]['p']
            result_recall[f'Mar@{k}'] += metric[k]['r']
    for k in k_range:
        p = result_precision[f'Map@{k}'] / data_len * 100
        r = result_recall[f'Mar@{k}'] / data_len * 100
        print(f"map@{k}: {round(p,2)}")
        print(f"mar@{k}: {round(r,2)}")
    avg_r_precision = r_precisions / data_len * 100
    print(f"avg_r_precision@{k}: {round(avg_r_precision,2)}")
    ndcg = 0
    mAP = 0
    for d in data:
        n = d['nums_relevant_doc']
        hit_list = d['hit_list']
        ndcg += calculate_nDCG(hit_list, n, 10)
        mAP += calculate_AP_at_K(hit_list, 10)
    ndcg /= data_len
    mAP /= data_len
    print(f"nDCG: {ndcg}")
    print(f"mAP: {mAP}")

    
def experiment_nobel_with_dense_embed_model(doc_embed_path, query_file, embed_model_name, save_dir_path):
    result_data = []
    embedder = load_embed_model_by_name(embed_model_name)
    memory_buffer = load_experiment_doc(save_dir_path=doc_embed_path)
    queries = load_query_file(query_file)
    for d in tqdm(queries):
        if 'embedding' in d.keys():
            query_embedding = np.array(d['embedding'])
        else:
            query_embedding = embedder.embedding(content = d['query'], return_type = 'nparray')
        query_doc = MemoryDoc()
        query_doc.content = d['query']
        query_doc.embedding = query_embedding
        matchs = memory_buffer.similarity_retrieval_memory(
            simi_query=query_doc,
            top_k=100,
            thresh_hold=0.01
        )
        predict_items = [match.content for match in matchs]
        #predict_names = [item.split('\n')[0] for item in predict_items]
        true_items = d['positive_text']
        #answer_names = [item.split('\n')[0] for item in true_items]

        metrics_at_k = {}
        for k in [1,3,5,10,20,50,100]:
            p, r = get_metric_at_k(k, true_items, predict_items)
            metrics_at_k[k] = {'p': p, 'r': r}
        r_precision = get_R_precision(true_items, predict_items)
        hit_list = get_hit_list(true_items, predict_items)
        new_d = {
            'nums_relevant_doc': len(true_items),
            'metrics_at_k': metrics_at_k,
            'r_precision': r_precision,
            'hit_list': hit_list,
            'predict_items': predict_items,
            'positive_text': true_items
        }
        # if "task_id" in d:
        #     new_d['task_id'] = d ['task_id']
        for key in d.keys():
            if key not in ["positive_text", "embedding"]:
                new_d[key] = d[key]
        result_data.append(new_d)
    savepath = save_dir_path + f'/result_{embed_model_name}_name.json'
    save_json(result_data, savepath)
    eval_result(result_data)
    # if "task_id" in queries[0]:
    #     plot_metrics_by_task(result_data)

def simple_tok(sent:str):
    return sent.lower().split()

def experiment_nobel_with_bm25(doc_path:str, query_file:str, embed_model_name:str, save_dir_path:str):
    result_data = []
    queries = load_query_file(query_file)
    corpus = read_json(doc_path)
    
    tok_corpus = [simple_tok(s) for s in corpus]
    dictionary = Dictionary(tok_corpus)
    bm25_model = OkapiBM25Model(dictionary=dictionary)
    bm25_corpus = bm25_model[list(map(dictionary.doc2bow, tok_corpus))]
    bm25_index = SparseMatrixSimilarity(bm25_corpus, num_docs=len(tok_corpus), num_terms=len(dictionary),normalize_queries=False, normalize_documents=False)
    tfidf_model = TfidfModel(dictionary=dictionary, smartirs='bnn')


    for d in tqdm(queries):
        query = simple_tok(d['query'])
        tfidf_query = tfidf_model[dictionary.doc2bow(query)]
        similarities = bm25_index[tfidf_query]
        top_100_indices_descending = np.argsort(similarities)[-100:][::-1]
        predict_items = [corpus[i] for i in top_100_indices_descending]
        try:
            true_items = d['positive_text']
        except:
            true_items = d['passages']
        metrics_at_k = {}
        for k in [1,3,5,10,20,50,100]:
            p, r = get_metric_at_k(k, true_items, predict_items)
            metrics_at_k[k] = {'p': p, 'r': r}
        r_precision = get_R_precision(true_items, predict_items)
        hit_list = get_hit_list(true_items, predict_items)
        new_d = {
            'nums_relevant_doc': len(true_items),
            'metrics_at_k': metrics_at_k,
            'r_precision': r_precision,
            'hit_list': hit_list
        }
        # if "task_id" in d:
        #     new_d['task_id'] = d ['task_id']
        for key in d.keys():
            if key not in ["positive_text", "embedding"]:
                new_d[key] = d[key]
        result_data.append(new_d) 
    savepath = save_dir_path + f'/result_{embed_model_name}_name_nobel.json'
    save_json(result_data, savepath)
    eval_result(result_data)

def experiment_with_bm25():
    embed_model_name = 'bm25'
    doc_path = '/data/wys/TS-Retriever-main/evaluation/data/numcial_constraint_v9/doc.json'
    query_file = '/data/wys/TS-Retriever-main/evaluation/data/numcial_constraint_v9/all_data/test/query.json'
    save_dir_path = '/data/wys/TS-Retriever-main/evaluation/temp_embed_files/numcial_constraint_v9/docs/bm25_embed_doc'
    experiment_nobel_with_bm25(
        doc_path=doc_path,
        query_file=query_file,
        embed_model_name = embed_model_name,
        save_dir_path = save_dir_path
    )

def experiment(embed_model_name_query, embed_model_name_doc, query_embed_dir, doc_embed_dir, save_dir_path=None):
    if embed_model_name_query == 'bm25':
        print('bm25')
        experiment_with_bm25()
    else:
        save_dir_path = doc_embed_dir if save_dir_path is None else save_dir_path
        query_file =  Path(query_embed_dir) / f"{embed_model_name_query}_query_embbed.json"
        experiment_nobel_with_dense_embed_model(doc_embed_dir, query_file, embed_model_name_query, save_dir_path)

if __name__ == '__main__':
    fire.Fire(experiment)


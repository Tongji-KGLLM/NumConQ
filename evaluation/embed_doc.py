from content_memory import OpenaiEmbedder, ContrieverEmbedder, MemoryDoc, MemoryBuffer
from utils import load_embed_model_by_name
from pathlib import Path
import json
from tqdm import tqdm
import os
import re
import fire

def batch_embed_query(data, embed_model, batch_size=16):
    embedder = embed_model
    doc_batch = []
    start_index = 0
    for d in tqdm(data, desc="Batch Embedding docs"):
        doc_batch.append(d['text'])
        if len(doc_batch) == batch_size:
            embeddings = embedder.batch_embedding(doc_batch, return_type='json')
            for i, emb in enumerate(embeddings):
                data[start_index + i]['embedding'] = emb
            start_index += len(doc_batch)
            doc_batch.clear()
    if doc_batch:
        embeddings = embedder.batch_embedding(doc_batch, return_type='json')
        start_index = len(data) - len(doc_batch)
        for i, emb in enumerate(embeddings):
            data[start_index + i]['embedding'] = emb
    return data

def generate_doc_embedding(embedding_save_path:str, file_path:str, embed_model_name:str) -> None:
    embed_model = load_embed_model_by_name(embed_model_name)
    memory_buffer = MemoryBuffer(file_path=embedding_save_path, embed_model=None)
    with open(file_path, 'r') as f:
        data = json.load(f)
    data_dict_list = []
    for d in data:
        data_dict_list.append({"text": d})
    data_dict_list = batch_embed_query(data_dict_list, embed_model=embed_model)

    for d in tqdm(data_dict_list, desc="Embedding docs"):
        memory_buffer.add_memory(content=d['text'], time=None, embedding=d['embedding'])
    memory_buffer.save_memory_to_binary()


if __name__ == "__main__":
    fire.Fire(generate_doc_embedding)
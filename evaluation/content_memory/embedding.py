from abc import ABC, abstractmethod
import requests
import openai
import numpy as np
import json
import time
import random
from .utils import Singleton, load_model, load_tokenizer, load_pipeline, load_config, extract_and_convert_numbers_to_words, remove_number, number_to_natural_words, number_to_hybrid_words
from peft import PeftConfig, PeftModel
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import List, Union
import re
#from sentence_transformers import SentenceTransformer

class Embedder(ABC):

    @abstractmethod
    def embedding(self, content: str):
        pass

    @abstractmethod
    def batch_embedding(self, contents):
        pass


class OpenaiEmbedder(Embedder):
    def __init__(self,api_base=None, api_key=None):
        self.token_limit = 8191
        if api_base is None or api_key is None:
            raise ValueError(f"Provide api_base(api_url) and api_key if use OpenaiEmbedder")
        self.api_base = api_base
        self.api_key = api_key
    def _embedding(self, content, model="text-embedding-ada-002",return_type='nparray'):
        """
        转接供应商的OpenAI服务，收费的，不要梯子，支持全部OpenAI模型
        默认的gpt-3.5-turbo
        :param prompt:
        :param model: 可选的模型包括：'gpt-3.5-turbo','gpt-3.5-turbo-16k','gpt-3.5-turbo-instruct','gpt-4','gpt-4-32k','text-davinci-003'
        :return:
        """
        proxies = {
            "http": None,
            "https": None,
        }
        #url = "https://api.closeai-proxy.xyz/v1/embeddings"
        url = self.api_base
        headers = {
            "Content-Type": "application/json",
            'Authorization': api_key,
        }
        data = {
            "model": model,
            "input": content
        }
        response = requests.request("POST", url, headers=headers, data=json.dumps(data), proxies=proxies)
        # print(response)
        res = response.json()
        if return_type == 'nparray':
            return np.array(res['data'][0]['embedding'])
        else:
            return res['data'][0]['embedding']
    def embedding(self, content, model="text-embedding-ada-002",return_type='nparray'):
        try:
            return self._embedding(content, model=model, return_type=return_type)
        except:
            time.sleep(10)
            return self._embedding(content, model=model, return_type=return_type)

class JinaaiEmbedder(Embedder):
    def __init__(self, model_name_or_path):
        self.model = load_model(model_name_or_path, local_files_only=True, trust_remote_code=True)
    def embedding(self, content, return_type = 'nparray'):
        content_list = [content]
        embeddings = self.model.encode(content_list)
        if return_type == 'nparray':
            return embeddings[0]
        else:
            return embeddings[0].tolist()
    
    def batch_embedding(self, contents,  return_type = 'nparray'):
        embeddings = self.model.encode(contents, max_length=2048)
        if return_type == 'nparray':
            return embeddings
        else:
            return embeddings.tolist()

class BGEM3Embedder(Embedder):
    def __init__(self, model_name_or_path: str, use_fp16: bool = True):
        from FlagEmbedding import BGEM3FlagModel
        self.model = BGEM3FlagModel(model_name_or_path, use_fp16=use_fp16)
    
    def embedding(self, content: str, return_type: str = 'nparray') -> Union[np.ndarray, List[float]]:
        content_list = [content]
        embeddings = self.model.encode(content_list, max_length=8192)['dense_vecs']
        if return_type == 'nparray':
            return embeddings[0]
        else:
            return embeddings[0].tolist()
    
    def batch_embedding(self, contents: List[str], return_type: str = 'nparray') -> Union[np.ndarray, List[List[float]]]:
        embeddings = self.model.encode(contents, max_length=8192)['dense_vecs']
        if return_type == 'nparray':
            return embeddings
        else:
            return embeddings.tolist()

class TasbEmbedder(Embedder):
    def __init__(self, model_name_or_path):
        self.model = load_model(model_name_or_path, use_safetensors=True)
        self.tokenizer = load_tokenizer(model_name_or_path)
    # def embedding(self, content, return_type = 'nparray'):
    #     inputs = self.tokenizer(content, return_tensors='pt')
    #     embeddings = self.model(**inputs)[0][:,0,:].squeeze(0)
    #     if return_type == 'nparray':
    #         return embeddings.detach().numpy()
    #     else:
    #         return embeddings.detach().numpy().tolist()
    def cls_pooling(self, model_output):
        return model_output.last_hidden_state[:,0]
    
    def batch_embedding(self, contents, return_type = 'nparray'):
        encoded_input = self.tokenizer(contents, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            model_output = self.model(**encoded_input, return_dict=True)
        embeddings = self.cls_pooling(model_output)
        if return_type == 'nparray':
            return embeddings.detach().numpy()
        else:
            return embeddings.detach().numpy().tolist()
    def embedding(self, content,  return_type = 'nparray'):
        embedding = self.batch_embedding([content], return_type = return_type)[0]
        return embedding

# class TasbEmbedder(Embedder):

#     def __init__(self, model_name_or_path):
#         self.model = SentenceTransformer(model_name_or_path)

#     def embedding(self, content, return_type = 'nparray'):
#         embedding = self.model.encode(content)
#         if return_type == 'nparray':
#             return embedding.detach().numpy()
#         else:
#             return embedding.detach().numpy().tolist()
        
#     def batch_embedding(self, contents, return_type = 'nparray'):
#         embeddings =  self.model.encode(contents)
#         if return_type == 'nparray':
#             return embeddings.detach().numpy()
#         else:
#             return embeddings.detach().numpy().tolist()

class ContrieverEmbedder(Embedder):
    def __init__(self, model_name_or_path):
        self.model = load_model(model_name_or_path)
        self.tokenizer = load_tokenizer(model_name_or_path)

    def mean_pooling(self, token_embeddings, mask):
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings

    def batch_embedding(self, contents, return_type = 'nparray'):
        inputs = self.tokenizer(contents, padding=True, truncation=True, return_tensors='pt')
        outputs = self.model(**inputs)
        embeddings = self.mean_pooling(outputs[0], inputs['attention_mask'])
        if return_type == 'nparray':
            return embeddings.detach().numpy()
        else:
            return embeddings.detach().numpy().tolist()

    def embedding(self, content, return_type = 'nparray'):
        return self.batch_embedding([content], return_type=return_type)[0]

class LoraContrieverEmbedder(Embedder):
    def __init__(self, model_name_or_path=None, lora_model_path=None):
        model = load_model(model_name_or_path)
        self.tokenizer = load_tokenizer(model_name_or_path)
        self.model = PeftModel.from_pretrained(model, lora_model_path)

    def mean_pooling(self, token_embeddings, mask):
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings
    
    def batch_embedding(self, contents, return_type = 'nparray'):
        inputs = self.tokenizer(contents, padding=True, truncation=True, return_tensors='pt')
        outputs = self.model(**inputs)
        embeddings = self.mean_pooling(outputs[0], inputs['attention_mask'])
        if return_type == 'nparray':
            return embeddings.detach().numpy()
        else:
            return embeddings.detach().numpy().tolist()
    
    def embedding(self, content, return_type = 'nparray'):
        return self.batch_embedding([content], return_type=return_type)[0]

class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Classifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

class RouterDualEncoderRetriever(Embedder):
    def __init__(self, query_encoder=None, passage_encoder=None, router_state_dict_path=None):
        self.query_encoder = query_encoder
        self.passage_encoder = passage_encoder
        router = Classifier(input_dim=768, hidden_dim=128, output_dim=1)
        router.load_state_dict(torch.load(router_state_dict_path))
        self.router = router
    
    def embedding(self, content: str, return_type = 'nparray'):
        embed = torch.tensor(self.passage_encoder.embedding(content=content))
        self.router.eval()
        with torch.no_grad():
            outputs = self.router(embed)
            predicted = (outputs.squeeze() > 0.5).float()
        query_embed = predicted * embed + (1-predicted) * self.query_encoder.embedding(content)
        if return_type == 'nparray':
            return query_embed
        else:
            return query_embed.tolist()



class DPRQueryEmbedder(Embedder):
    def __init__(self, model_name_or_path: str = "facebook/dpr-question_encoder-single-nq-base"):
        from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer
        self.tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(model_name_or_path)
        self.model = DPRQuestionEncoder.from_pretrained(model_name_or_path)
    
    def embedding(self, content: str, return_type: str = 'nparray') -> Union[np.ndarray, List[float]]:
        input_ids = self.tokenizer(content, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            embeddings = self.model(input_ids).pooler_output
        if return_type == 'nparray':
            return embeddings.numpy()[0]
        else:
            return embeddings[0].tolist()
    
    def batch_embedding(self, contents: List[str], return_type: str = 'nparray') -> Union[np.ndarray, List[List[float]]]:
        input_ids = self.tokenizer(contents, return_tensors="pt", padding=True, truncation=True)["input_ids"]
        with torch.no_grad():
            embeddings = self.model(input_ids).pooler_output
        if return_type == 'nparray':
            return embeddings.numpy()
        else:
            return embeddings.tolist()

class DPRDocEmbedder(Embedder):
    def __init__(self, model_name_or_path: str = "facebook/dpr-question_encoder-single-nq-base"):
        from transformers import DPRContextEncoder, DPRContextEncoderTokenizer
        self.tokenizer = DPRContextEncoderTokenizer.from_pretrained(model_name_or_path)
        self.model = DPRContextEncoder.from_pretrained(model_name_or_path)
    
    def embedding(self, content: str, return_type: str = 'nparray') -> Union[np.ndarray, List[float]]:
        input_ids = self.tokenizer(content, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            embeddings = self.model(input_ids).pooler_output
        if return_type == 'nparray':
            return embeddings.numpy()[0]
        else:
            return embeddings[0].tolist()
    
    def batch_embedding(self, contents: List[str], return_type: str = 'nparray') -> Union[np.ndarray, List[List[float]]]:
        input_ids = self.tokenizer(contents, return_tensors="pt", padding=True, truncation=True)["input_ids"]
        with torch.no_grad():
            embeddings = self.model(input_ids).pooler_output
        if return_type == 'nparray':
            return embeddings.numpy()
        else:
            return embeddings.tolist()


class DigitContrieverEmbedder(Embedder):
    def __init__(self, model_name_or_path):
        self.model = load_model(model_name_or_path)
        self.tokenizer = load_tokenizer(model_name_or_path)

    def mean_pooling(self, token_embeddings, mask):
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings

    def embedding(self, content, return_type = 'nparray'):
        return self.batch_embedding([content], return_type=return_type)[0]

    def batch_embedding(self, contents, return_type = 'nparray'):
        convert_contents = []
        for c in contents:
            convert_contents.append(extract_and_convert_numbers_to_words(c, number_to_natural_words))
        #contents = convert_contents
        inputs = self.tokenizer(convert_contents, padding=True, truncation=True, return_tensors='pt')
        outputs = self.model(**inputs)
        embeddings = self.mean_pooling(outputs[0], inputs['attention_mask'])
        if return_type == 'nparray':
            return embeddings.detach().numpy()
        else:
            return embeddings.detach().numpy().tolist()

class WoDigitContrieverEmbedder(Embedder):
    def __init__(self, model_name_or_path):
        self.model = load_model(model_name_or_path)
        self.tokenizer = load_tokenizer(model_name_or_path)

    def mean_pooling(self, token_embeddings, mask):
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings

    def embedding(self, content, return_type = 'nparray'):
        return self.batch_embedding([content], return_type=return_type)[0]
    
    def batch_embedding(self, contents, return_type = 'nparray'):
        convert_contents = []
        for c in contents:
            convert_contents.append(extract_and_convert_numbers_to_words(c, remove_number))
        #contents = convert_contents
        inputs = self.tokenizer(convert_contents, padding=True, truncation=True, return_tensors='pt')
        outputs = self.model(**inputs)
        embeddings = self.mean_pooling(outputs[0], inputs['attention_mask'])
        if return_type == 'nparray':
            return embeddings.detach().numpy()
        else:
            return embeddings.detach().numpy().tolist()



class HybridDigitContrieverEmbedder(Embedder):
    def __init__(self, model_name_or_path):
        self.model = load_model(model_name_or_path)
        self.tokenizer = load_tokenizer(model_name_or_path)

    def mean_pooling(self, token_embeddings, mask):
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings

    def embedding(self, content, return_type = 'nparray'):
        return self.batch_embedding([content], return_type=return_type)[0]

    def batch_embedding(self, contents, return_type = 'nparray'):
        convert_contents = []
        for c in contents:
            convert_contents.append(extract_and_convert_numbers_to_words(c, number_to_hybrid_words))
        #contents = convert_contents
        inputs = self.tokenizer(convert_contents, padding=True, truncation=True, return_tensors='pt')
        outputs = self.model(**inputs)
        embeddings = self.mean_pooling(outputs[0], inputs['attention_mask'])
        if return_type == 'nparray':
            return embeddings.detach().numpy()
        else:
            return embeddings.detach().numpy().tolist()

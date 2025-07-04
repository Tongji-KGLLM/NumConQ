from transformers import pipeline, AutoTokenizer, AutoModel
import torch
import json
import re

class Singleton:
    def __init__(self, cls):
        self._cls = cls
    def instance(self, **kwargs):
        try:
            return self._instance
        except:
            self._instance = self._cls(**kwargs)
            return self._instance

def load_config(config_path):
    def wrapper(cls):
        cls.config = json.load(config_path)
        return cls
    return wrapper

def load_pipeline(modelpath):
    pipe = pipeline("text-generation", model=modelpath, torch_dtype=torch.bfloat16, device_map="auto")
    return pipe

def load_model(modelpath, local_files_only=False, trust_remote_code=False, use_safetensors=False):
    model = AutoModel.from_pretrained(modelpath, local_files_only=local_files_only, trust_remote_code=trust_remote_code, use_safetensors=use_safetensors)
    return model

def load_tokenizer(modelpath):
    tokenizer = AutoTokenizer.from_pretrained(modelpath)
    return tokenizer

def number_to_natural_words(num):
    units = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    teens = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", 
                "seventeen", "eighteen", "nineteen"]
    tens = ["", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", 
            "eighty", "ninety"]
    def convert_chunk(chunk):
        if chunk == 0:
            return ""
        words = []
        if chunk // 100 > 0:
            words.append(units[chunk // 100])
            words.append("hundred")
        if chunk % 100 >= 20:
            words.append(tens[(chunk % 100) // 10])
            if chunk % 10 > 0:
                words.append(units[chunk % 10])
        elif 10 <= chunk % 100 < 20:
            words.append(teens[chunk % 100 - 10])
        else:
            if chunk % 10 > 0:
                words.append(units[chunk % 10])
        return ' '.join(words)

    if isinstance(num, int):
        integer_part = num
        fractional_part = 0
    else:
        integer_part = int(num)
        fractional_part = round(num - integer_part, 2)  # 保留两位小数

    if integer_part == 0 and fractional_part == 0:
        return "zero"

    scales = ["", "thousand", "million", "billion", "trillion"]
    words = []
    scale_index = 0

    # 处理整数部分
    while integer_part > 0:
        chunk = integer_part % 1000
        if chunk != 0:
            chunk_words = convert_chunk(chunk)
            if scale_index > 0:
                chunk_words += " " + scales[scale_index]
            words.insert(0, chunk_words)
        integer_part = integer_part // 1000
        scale_index += 1

    # 处理小数部分
    if fractional_part > 0:
        fractional_words = []
        fractional_str = f"{fractional_part:.2f}"  # 保留两位小数
        cents = int(fractional_str.split('.')[1])  # 提取小数部分
        if cents > 0:
            if len(words) > 0:
                fractional_words.append("and")
            fractional_words.append(convert_chunk(cents))
            fractional_words.append("cents" if cents != 1 else "cent")
        words.append(' '.join(fractional_words))

    return ' '.join(words)


def number_to_hybrid_words(num):
    if int(num) < 3000:
        return str(num)
    units = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    teens = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", 
                "seventeen", "eighteen", "nineteen"]
    tens = ["", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", 
            "eighty", "ninety"]
    def convert_chunk(chunk):
        if chunk == 0:
            return ""
        words = []
        if chunk // 100 > 0:
            words.append(units[chunk // 100])
            words.append("hundred")
        if chunk % 100 >= 20:
            words.append(tens[(chunk % 100) // 10])
            if chunk % 10 > 0:
                words.append(units[chunk % 10])
        elif 10 <= chunk % 100 < 20:
            words.append(teens[chunk % 100 - 10])
        else:
            if chunk % 10 > 0:
                words.append(units[chunk % 10])
        return ' '.join(words)

    if isinstance(num, int):
        integer_part = num
        fractional_part = 0
    else:
        integer_part = int(num)
        fractional_part = round(num - integer_part, 2)  # 保留两位小数

    if integer_part == 0 and fractional_part == 0:
        return "zero"

    scales = ["", "thousand", "million", "billion", "trillion"]
    words = []
    scale_index = 0

    # 处理整数部分
    while integer_part > 0:
        chunk = integer_part % 1000
        if chunk != 0:
            chunk_words = convert_chunk(chunk)
            if scale_index > 0:
                chunk_words += " " + scales[scale_index]
            words.insert(0, chunk_words)
        integer_part = integer_part // 1000
        scale_index += 1

    # 处理小数部分
    if fractional_part > 0:
        fractional_words = []
        fractional_str = f"{fractional_part:.2f}"  # 保留两位小数
        cents = int(fractional_str.split('.')[1])  # 提取小数部分
        if cents > 0:
            if len(words) > 0:
                fractional_words.append("and")
            fractional_words.append(convert_chunk(cents))
            fractional_words.append("cents" if cents != 1 else "cent")
        words.append(' '.join(fractional_words))

    return ' '.join(words)

def remove_number(num):
    return ''

def extract_and_convert_numbers_to_words(text, number_to_words):
    # 使用正则表达式找到所有数字（包括整数、小数和带逗号的数字）
    numbers = re.finditer(r'\d+(?:,\d{3})*(?:\.\d+)?', text)
    
    # 将匹配到的数字替换为对应的英文单词
    result = text
    for match in reversed(list(numbers)):  # 从后往前替换，避免索引问题
        num_str = match.group().replace(',', '')  # 去除逗号
        if '.' in num_str:
            # 处理小数
            converted = number_to_words(float(num_str))
        else:
            # 处理整数
            converted = number_to_words(int(num_str))
        # 替换原始文本中的数字
        result = result[:match.start()] + converted + result[match.end():]
    
    return result
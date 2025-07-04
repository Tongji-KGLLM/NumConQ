import re
import json
import copy
from functools import partial
from pathlib import Path

def read_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            data.append(json.loads(line.strip()))
    return data

def save_jsonl(data, file_path):
    """
    将 Python 对象列表保存为 JSON Lines 格式的文件。

    :param data: 包含 Python 对象的列表，每个对象将被序列化为 JSON 并写入文件。
    :param file_path: 要保存的文件路径。
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line + '\n')

def _extract_and_convert_numbers_to_words(text, number_to_words):
    # 使用正则表达式找到所有数字（包括整数和小数）
    numbers = re.finditer(r'\d+\.\d+|\d+', text)
    
    # 将匹配到的数字替换为对应的英文单词
    result = text
    for match in reversed(list(numbers)):  # 从后往前替换，避免索引问题
        num_str = match.group()
        if '.' in num_str:
            # 处理小数
            converted = number_to_words(float(num_str))
        else:
            # 处理整数
            converted = number_to_words(int(num_str))
        # 替换原始文本中的数字
        result = result[:match.start()] + converted + result[match.end():]
    
    return result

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

def number_to_hybird_words(num, threshold):
    if int(num) < threshold:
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

def number_to_words(num):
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

def convert_file(threshold):
    train_fp = '/data/wys/TS-Retriever-main/train/dataset_6/original/train.jsonl'
    test_fp = '/data/wys/TS-Retriever-main/train/dataset_6/original/val.jsonl'
    train_data = read_jsonl(train_fp)
    test_data = read_jsonl(test_fp)
    number_to_hybird_words_threshold = partial(number_to_hybird_words, threshold=threshold)
    def convert_data(data):
        new_data = []
        for d in data:
            original_question = d['question']
            d['question'] = extract_and_convert_numbers_to_words(d['question'], number_to_hybird_words_threshold)
            for pos_dict in d['positive_ctxs']:
                pos_dict['text'] = extract_and_convert_numbers_to_words(pos_dict['text'], number_to_hybird_words_threshold)
            for neg_dict in d['negative_ctxs']:
                neg_dict['text'] = extract_and_convert_numbers_to_words(neg_dict['text'], number_to_hybird_words_threshold)
            # new_d = copy.deepcopy(d)
            # if original_question == new_d['question']:
            #     new_d['question'] = extract_and_convert_numbers_to_words(d['question'], number_to_words)
            #     for pos_dict in new_d['positive_ctxs']:
            #         pos_dict['text'] = extract_and_convert_numbers_to_words(pos_dict['text'], number_to_words)
            #     for neg_dict in new_d['negative_ctxs']:
            #         neg_dict['text'] = extract_and_convert_numbers_to_words(neg_dict['text'], number_to_words)
            #     new_data.append(new_d)
            new_data.append(d)
        return new_data

    train_data = convert_data(train_data)
    test_data = convert_data(test_data)
    Path(f"hybrid_{threshold}").mkdir()
    save_train_fp = f'/data/wys/TS-Retriever-main/train/dataset_6/hybrid_{threshold}/train.jsonl'
    save_jsonl(train_data, save_train_fp)
    save_test_fp = f'/data/wys/TS-Retriever-main/train/dataset_6/hybrid_{threshold}/val.jsonl'
    save_jsonl(test_data, save_test_fp)

if __name__ == '__main__':
    convert_file(threshold=10000)
    


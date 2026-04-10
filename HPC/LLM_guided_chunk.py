from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import time
from openai import OpenAI
import pymupdf
import pytesseract
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import re


def load_txt(file):
    max_length = 100000
    with open(file, 'r') as file:
        content = file.read()
    content = content.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
    return content[:max_length]

def parse_chunk_output(output_text, json_res):
    """
    解析 LLM 输出的分段结果
    返回 list，每个元素是 dict: {"start": int, "end": int, "summary": str}
    """
  
    range_list = []

    # pattern = re.compile(r"\[([^\]]+)\]:\s*(.*?)(?=;\s*\[|\n\[|$)", re.DOTALL)
    pattern = re.compile(r"\[([^\]]+)\]:\s*(.*?)(?=\n-?\s*\[|$)", re.DOTALL)

    matches = pattern.findall(output_text)

    for i, (pages_str, summary) in enumerate(matches):
        pages = list(map(str, re.findall(r"\d+", pages_str)))
        range = "[" + pages[0] + ":" + pages[-1] + "]"

        range_list.append(range)
        json_res[range] = summary.strip()
        

    return range_list

def gpt_generate(messages, openai_args):
    api_key = openai_args['api_key']
    base_url = openai_args['base_url']
    model = openai_args['model']
    # model="gpt-5-mini-2025-08-07"

    client = OpenAI(api_key=api_key, base_url=base_url)
    
    # 发送请求到 GPT
    response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0
        )

    # 输出结果
    return response.choices[0].message.content

def process_sub_summary(sub_summary, pos, openai_args):
    for doc_id in tqdm(sub_summary, total=len(sub_summary), desc=f"Group {pos}"):
        if True:
            try:
                summary_dir = os.path.join(summary_root, doc_id)
                chunk_dir = os.path.join(chunk_root, doc_id)

                os.makedirs(chunk_dir, exist_ok=True)
                raw_txt_result = ""
                json_result = {}
                doc_range_list = []

                page_nums = len(os.listdir(summary_dir))
                if page_nums < 50:
                    batch_size = 10
                elif 50 <= page_nums < 200:
                    batch_size = 20
                else:
                    batch_size = 40

                batch_ranges = [
                    range(i + 1, min(i + batch_size + 1, page_nums + 1)) 
                    for i in range(0, page_nums, batch_size)
                ]


                for batch_range in batch_ranges:
                    grouping_messages = [
                        {
                            "role": "system",
                            "content": """You are an expert document analyst.
You will be given a list of information for consecutive document pages from a document.
Your task is to group consecutive pages into coherent page ranges, where each range covers pages that discuss the same topic.
Different ranges must focus on distinct topics.

Output Format:
[start page number, end page number]: summary, element information
Note:
the summary should be short and concise in one or two sentence.
the element information should focus on visually-rich element like table, figure, chart, diagram, you should tell me which page contains what element.
"""
                        },
                        {"role": "user", "content": "Here are the page summaries:\n"}
                    ]

                    for page_num in batch_range:
                        txt_file = os.path.join(summary_dir, f"page_{page_num}.txt")
                        grouping_messages[1]["content"] += (
                            f"***Page {page_num} is following***: {load_txt(txt_file)}\n"
                        )

                    response = gpt_generate(grouping_messages, openai_args)
                    batch_range_list = parse_chunk_output(response, json_result)
                    raw_txt_result += response
                    doc_range_list.append(batch_range_list)

                tmp_result = [{
                    'raw_txt': raw_txt_result,
                    'doc_range_list': doc_range_list
                }]
                tmp_path = os.path.join(chunk_dir, 'tmp.json')
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(tmp_result, f, ensure_ascii=False, indent=2)


                for i in range(len(doc_range_list) - 1):
                    batch_range_1 = doc_range_list[i]
                    batch_range_2 = doc_range_list[i + 1]
                    
                    tail = batch_range_1[-1]
                    tail_nums = list(map(int, re.findall(r"\d+", tail)))
                    tail_start = tail_nums[0]
                    tail_end = tail_nums[-1]

                    head = batch_range_2[0]
                    head_nums = list(map(int, re.findall(r"\d+", head)))
                    head_start = head_nums[0]
                    head_end = head_nums[-1]

                    if len(batch_range_2) == 1:
                        batch_range_2[0] = "[" + str(tail_start) + ":" + str(head_end) + "]"
                        continue

                    page_list = list(range(tail_start, tail_end + 1)) + list(range(head_start, head_end + 1))

                    grouping_messages = [
                        {
                            "role": "system",
                            "content": """You are an expert document analyst.
You will be given a list of information for consecutive document pages from a document.
Your task is to group consecutive pages into coherent page ranges, where each range covers pages that discuss the same topic.
Different ranges must focus on distinct topics.

Output Format:
[start page number, end page number]: summary, element information
Note:
the summary should be short and concise in one or two sentence.
the element information should focus on visually-rich element like table, figure, chart, diagram, you should tell me which page contains what element.
"""
                        },
                        {"role": "user", "content": "Here are the page summaries:\n"}
                    ]

                    for page_num in page_list:
                        txt_file = os.path.join(summary_dir, f"page_{page_num}.txt")
                        grouping_messages[1]["content"] += (
                            f"***Page {page_num} is following***: {load_txt(txt_file)}\n"
                        )

                    response = gpt_generate(grouping_messages, openai_args).lower()
                    json_result.pop(tail)
                    json_result.pop(head)
                    parse_chunk_output(response, json_result)

                final_path = os.path.join(chunk_dir, 'final.json')
                with open(final_path, "w", encoding="utf-8") as f:
                    json.dump(json_result, f, ensure_ascii=False, indent=2)

            except Exception as e:
                print(f"❌ 文档 {doc_id} 处理失败，错误信息: {e}")
                error_log = os.path.join(chunk_root, "error_log.txt")
                with open(error_log, "a", encoding="utf-8") as log:
                    log.write(f"{doc_id}: {str(e)}\n")
                continue

            print('\n')

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--summary_root', type=str, default='PATH/TO/SUMMARY_DIRS')
    parser.add_argument('--chunk_root', type=str, default='PATH/TO/CHUNK_DIRS')
    parser.add_argument('--api_key', type=str)
    parser.add_argument('--base_url', type=str)
    parser.add_argument('--model', type=str)
    parser.add_argument('--n_proc', type=int, default=4)


    args = parser.parse_args()

    summary_root = args.summary_root
    chunk_root = args.chunk_root
    os.makedirs(chunk_root, exist_ok=True)

    openai_args = {
        'api_key': args.api_key,
        'base_url': args.base_url,
        'model': args.model
    }

    all_summary = sorted(os.listdir(summary_root))


    n = len(all_summary)  
    chunk_size = n // args.n_proc  

    sub_summarys = [all_summary[i:i+chunk_size] for i in range(0, n, chunk_size)]


    with ThreadPoolExecutor() as executor:
        for i, sub_summary in enumerate(sub_summarys):
            executor.submit(process_sub_summary, sub_summary, i, openai_args)
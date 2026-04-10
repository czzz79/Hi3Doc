import json
import os
import time

from openai import OpenAI
from tqdm import tqdm
import re

import pymupdf
import pytesseract
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer



def get_summary(chunk_json):
    with open(chunk_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    def parse_range(key):
        nums = list(map(int, re.findall(r"\d+", key)))
        return nums[0], nums[-1]

    # 按起始页排序
    sorted_items = sorted(data.items(), key=lambda x: parse_range(x[0])[0])

    # 结构化存储，方便后续查找
    structured = []
    for key, value in sorted_items:
        start, end = parse_range(key)
        structured.append({
            "range": (start, end),
            "text": value
        })

    # 如果还需要拼接成文本给 LLM
    ordered_text = []
    for item in structured:
        start, end = item["range"]
        page_str = f"Pages {start}-{end}"
        ordered_text.append(f"{page_str}: {item['text']}")
    final_text = "\n".join(ordered_text)

    return structured, final_text

def gpt_generate(messages, openai_args):

    api_key = openai_args['api_key']
    base_url = openai_args['base_url']
    model = openai_args['model']

    client = OpenAI(api_key=api_key, base_url=base_url)
    # model="gpt-5-mini-2025-08-07"

    # 发送请求到 GPT
    response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0
        )

    # 输出结果
    return response

def semantic_retrieval_stage1(all_qa, chunk_root, output_path, openai_args):

    for i, qa in tqdm(enumerate(all_qa), total=len(all_qa)):
        try:
            if True:
                # TODO
                # different datasets have different keys for doc_id. 
                # Refer to eval/test.py
                doc_id = qa['doc_no']
                question = qa['question']

                chunk_dir = os.path.join(chunk_root, doc_id)
                chunk_json = os.path.join(chunk_dir, 'final.json')


                structured, summaries_text = get_summary(chunk_json)

                messages = [
                            {
                                "role": "system",
                                "content":"""You are an intelligent document-understanding agent.  
You will be given a document divided into numbered segments, each with:  
- a text summary of the content, and  
- element information describing the types of elements (e.g., text, chart, table, image, diagram) on those pages.  
You will also be given a user question about the document.  

Your task:  
- Select the document segments that are most relevant to answering the question.  
- Output only their ranges in the format:  
[x:y]  
[a:b]  
[c:d]  

Important rules:   
- Output only the ranges, nothing else.  
- If the question is an enumeration or listing type, lean towards keeping any potentially relevant segments. For example, if the question is "How many tables are there?", you should keep all segments that contain tables."""
                            },
                            {
                                "role": "user",
                                "content":  "Here are the page chunks and corresponding chunk summary with element information:\n" + summaries_text +'\n\n' + "Here is the question about the document:" + question
                            }
                ]

                response = None
                max_retries = 5
                retries = 0

                while response is None and retries < max_retries:
                    try:
                        response = gpt_generate(messages, openai_args)

                        if not hasattr(response, "choices") or not response.choices:
                            response = None
                            raise ValueError("Invalid response format")
                    except Exception as e:
                        print(f"Error in gpt_generate: {e}")
                        response = None
                        retries += 1
                        time.sleep(2)  

                if response is None:
                    raise RuntimeError("Failed to get a valid response after retries")

                response = response.choices[0].message.content

                print(question)
                print(qa['evidence_pages'])
                print(response)

                qa['pred_chunk'] = response
                matches = re.findall(r"\[(\d+):(\d+)\]", response)

                page_ranges = []
                for start, end in matches:
                    start, end = int(start), int(end)
                    page_ranges.append({"range": (start, end)})


                pages = set()
                for page_range in page_ranges:
                    start, end = page_range["range"]
                    pages.update(range(start, end + 1))

                evidence_pages = sorted(pages)
                print(evidence_pages)
                qa['pred_pages'] = evidence_pages

        except Exception as e:
            print(f"Error processing QA pair {i}: {e}")
            qa['pred_pages'] = []

    if output_path.endswith('.jsonl'):
        with open(output_path, "w", encoding="utf-8") as f:
            for qa in all_qa:
                f.write(json.dumps(qa, ensure_ascii=False) + "\n")
    elif output_path.endswith('.json'):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_qa, f, ensure_ascii=False, indent=4)



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--chunk_root', type=str, default='PATH/TO/CHUNK_DIRS')
    parser.add_argument('--qa_path', type=str, default='PATH/TO/QA_JSONL_OR_JSON')
    parser.add_argument('--output_path', type=str, default='PATH/TO/OUTPUT_JSONL_OR_JSON')
    parser.add_argument('--api_key', type=str)
    parser.add_argument('--base_url', type=str)
    parser.add_argument('--model', type=str)

    args = parser.parse_args()

    if args.qa_path.endswith('.jsonl'):
        with open(args.qa_path, "r", encoding="utf-8") as f:
            all_qa= [json.loads(line) for line in f]
    elif args.qa_path.endswith('.json'):
        with open(args.qa_path, "r", encoding="utf-8") as f:
            all_qa= json.load(f)

    openai_args = {
        'api_key': args.api_key,
        'base_url': args.base_url,
        'model': args.model
    }

    semantic_retrieval_stage1(all_qa, args.chunk_root, args.output_path, openai_args)
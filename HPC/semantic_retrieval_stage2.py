from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import time
from openai import OpenAI
from tqdm import tqdm

def gpt_generate(messages, openai_args):
    api_key = openai_args['api_key']
    base_url = openai_args['base_url']
    model = openai_args['model']

    client = OpenAI(api_key=api_key, base_url=base_url)

    # model="gpt-5-mini-2025-08-07"

    response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0
        )

    return response

def process_chunk(stage1_chunk, summary_root, batch_id, openai_args):

    results = []
    for i, qa in tqdm(enumerate(stage1_chunk, 0), total=len(stage1_chunk), desc=f"Processing batch {batch_id}", position=batch_id):
        if True:
            question = qa['question']
            doc_id = qa['doc_no'] + '.pdf'

            chunk_retr_pages = qa['pred_pages']
            print(chunk_retr_pages)


            combined_pages = sorted(set(chunk_retr_pages))
            print(combined_pages)

            summary_dir = os.path.join(summary_root, doc_id.replace('.pdf', ''))

            messages = [
                {
                    "role": "system",
                    "content": """You will be given:
- A list of candidate pages with summaries, in the format page_no: summary
- A document-related question

Your task:
- Remove pages that are most likely irrelevant or unwanted.

Important rules:
1. The goal is to keep any possible pages that might help answer the question.
2. If the question explicitly mentions page numbers, always keep those pages.
3. If the question explicitly mentions element names like figure 1, always keep those pages that containing element names. 
4. If the question is an enumeration or listing type, lean towards keeping any potentially relevant pages. For example, if the question is "How many tables are there?", you should keep all pages that contain tables.
5. Some question may be multi-hop, you should keep all pages that might be relevant to any hop of the question.

Output format:
[list of page numbers that should be kept]
"""
                },
                {
                    "role": "user",
                    "content": ""
                }
            ]


            messages[1]["content"] = "Candidate pages:\n"
            for p in combined_pages:   # ✅ 现在只用一个集合
                summary_path = os.path.join(summary_dir, f'page_{p}.txt')
                if os.path.exists(summary_path):
                    with open(summary_path, "r", encoding="utf-8") as f:
                        summary = f.read().strip()
                        summary = re.sub(r"\n+", "; ", summary)
                        summary = re.sub(r"\s+", " ", summary).strip()
                    messages[1]["content"] += f"***Page {p}***: {summary}\n\n"
                else:
                    messages[1]["content"] += f"Page {p}: [No summary available]\n"

            messages[1]["content"] += f"\nQuestion: {question}\n"

            # print(messages)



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
            # print(response)

            try:
                kept_pages = json.loads(response)
            except json.JSONDecodeError:
                print("⚠️ 解析失败，保留原始字符串")
                kept_pages = response

            

            qa["kept_pages"] = kept_pages
        results.append(qa)
    
    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--chunk_retrieval_path', type=str, default='PATH/TO/CHUNK_DIRS')
    parser.add_argument('--summary_root', type=str, default='PATH/TO/SUMMARY_DIRS')
    parser.add_argument('--output_path', type=str, default='PATH/TO/OUTPUT_JSONL_OR_JSON')
    parser.add_argument('--api_key', type=str)
    parser.add_argument('--base_url', type=str)
    parser.add_argument('--model', type=str)
    parser.add_argument('--n_proc', type=int, default=5)

    args = parser.parse_args()


    if args.chunk_retrieval_path.endswith('.jsonl'):
        with open(args.chunk_retrieval_path, "r", encoding="utf-8") as f:
            stage1_retr =  [json.loads(line) for line in f]
    elif args.chunk_retrieval_path.endswith('.json'):
        with open(args.chunk_retrieval_path, "r", encoding="utf-8") as f:
            stage1_retr = json.load(f)

    summary_root = args.summary_root

    n_proc = args.n_proc
    chunk_size = len(stage1_retr) // n_proc

    stage1_retr_chunks = [stage1_retr[i:i+chunk_size] for i in range(0, len(stage1_retr), chunk_size)]
    colpali_retr_chunks = [colpali_retr[i:i+chunk_size] for i in range(0, len(colpali_retr), chunk_size)]

    openai_args = {
        'api_key': args.api_key,
        'base_url': args.base_url,
        'model': args.model
    }

    all_results = []

    with ThreadPoolExecutor(max_workers=n_proc) as executor:
        futures = [
            executor.submit(process_chunk, stage1_chunk, summary_root, i, openai_args)
            for i, stage1_chunk in enumerate(stage1_retr_chunks)
        ]

        for future in as_completed(futures):
            all_results.extend(future.result())

    if args.output_path.endswith('.jsonl'):
        with open(args.output_path, "w", encoding="utf-8") as f:
            for qa in all_results:
                f.write(json.dumps(qa, ensure_ascii=False) + "\n")
    elif args.output_path.endswith('.json'):
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=4)

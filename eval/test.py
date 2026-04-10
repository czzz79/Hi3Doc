import argparse

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import sys

from tqdm import tqdm
sys.path.append('/home/user7/workspace1/MedRAX/our_test')

from model.gpt import gptRunner
from model.qwen2_5 import qwen2_5Runner
from model.internvl2_5 import internvl2_5Runner
from model.internvl2_5_8b import internvl2_5_8bRunner

def getrunner(args):  
    if 'gpt' in args.model_name.lower():
        return gptRunner(args.model_name, args.pf_name, args.dataset_name, args.batch_size)
    elif 'qwen2.5' in args.model_name.lower():
        model_size = args.model_name.split('_')[-1]
        return qwen2_5Runner(model_size, args.dataset_name, args.batch_size)
    elif 'internvl2.5' in args.model_name.lower():
        model_size = args.model_name.split('_')[-1]
        return internvl2_5_8bRunner(model_size, args.dataset_name, args.batch_size)
    
def get_qa(args):
    qa_path = args.qa_path
    if 'jsonl' in qa_path: 
        with open(qa_path, "r", encoding="utf-8") as f:
            all_qa= [json.loads(line) for line in f]
    else:
        with open(qa_path, "r", encoding="utf-8") as f:
            all_qa= json.load(f)
    return all_qa

def save_res(all_results, res_path):
    if 'jsonl' in res_path:
        with open(res_path, "w", encoding="utf-8") as f:
            for res in all_results:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
    else:
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

def normalize_preds(pred):
    numbers = []
    if isinstance(pred, list):
        for item in pred:
            if isinstance(item, int):
                numbers.append(item)
            elif isinstance(item, str):
                nums = re.findall(r'\d+', item)
                numbers.extend(int(n) for n in nums)
    elif isinstance(pred, str):
        nums = re.findall(r'\d+', pred)
        numbers.extend(int(n) for n in nums)
    return numbers

def process_chunk(runner, chunk, img_root, docid_key, retrieval_key, topk, i):
    results = []
    for qa in tqdm(chunk, total=len(chunk), desc=f"Processing chunk {i}",position=i):
        try:
            # if qa["response"] == "r":
            # if "Error:" in qa['response']:

            if True:

            # if qa['question'] == "Based on \"PSEUDOCODE FOR RETRIEVAL METHODS\", which algorithm has more number of lines? (Give the algorithm name)":
            # if qa['qa_id'] == 2031:
            # if len((qa[retrieval_key])) > 5:
            # if 'error code' in qa['response'].lower():
            # if qa['question'] == "How many charts and tables in this report are sourced from Annual totals of Pew Research Center survey data?":
            # if qa['question'] == "According to this report, how many charts provide no opinions only from the \"no lean\" group?":
                doc_id = qa[docid_key]
                if '.pdf' not in doc_id.lower():
                    doc_id += '.pdf'
                
                if 'colpali' in retrieval_key.lower() or 'visrag' in retrieval_key.lower() or 'vdocrag' in retrieval_key.lower():
                    offset = 1
                else:
                    offset = 0

                # print(offset)
                # print(retrieval_key)
                
                pred_pages = [p + offset for p in normalize_preds(qa[retrieval_key])[:topk]]

                pred_pages = [p for p in sorted(pred_pages)]

                question = qa['question']
                img_dir = os.path.join(img_root, f"{doc_id.replace('.pdf','')}")

                # 模型调用
                response = runner.answer_with_batches(pred_pages, img_dir, question)
                # response = answer_with_batches_qwen(model, processor, pred_pages, img_dir, question)


                print('---')
                print(question)
                print(pred_pages)
                print(response)
                print('----')
                qa['response'] = response
        except Exception as e:
            qa['response'] = f"[Error: {str(e)}]"
        results.append(qa)
    return results

def main():
    parser = argparse.ArgumentParser(description="Example script")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--pf_name", type=str, default='uiui', required=False)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--qa_path", type=str, required=True)
    parser.add_argument("--img_root", type=str, required=True)
    parser.add_argument("--res_path", type=str, required=True)
    parser.add_argument("--retrieval_key", type=str, required=True)
    parser.add_argument("--topk", type=int, required=True)
    

    args = parser.parse_args()

    runner = getrunner(args)
    all_qa = get_qa(args)

    if 'dude' in args.dataset_name.lower():
        docid_key = 'docId'
    if 'slide' in args.dataset_name.lower():
        docid_key = 'deck_name'
    if 'longdoc' in args.dataset_name.lower():
        docid_key = 'doc_no'
    if 'mmlong' in args.dataset_name.lower():
        docid_key = 'doc_id'



    if 'gpt' in args.model_name.lower():
        n_proc = 3 
        # chunk_size = len(all_qa) // n_proc

        # chunks = [all_qa[i:i+chunk_size] for i in range(0, len(all_qa), chunk_size)]
        
        chunk_size = math.ceil(len(all_qa) / n_proc)

        chunks = [all_qa[i*chunk_size : (i+1)*chunk_size] for i in range(n_proc)]

        all_results = []

        with ThreadPoolExecutor(max_workers=n_proc) as executor:
            futures = [executor.submit(process_chunk, runner, chunk, args.img_root, docid_key, args.retrieval_key, args.topk, i) for i, chunk in enumerate(chunks)]

            for future in as_completed(futures):
                all_results.extend(future.result())



    else:
        all_results = process_chunk(runner, all_qa, args.img_root, docid_key, args.retrieval_key, args.topk, 0)



    save_res(all_results, args.res_path)



   
if __name__ == "__main__":
    main()

import argparse
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from colpali_engine.models.paligemma_colbert_architecture import ColPali
from colpali_engine.trainer.retrieval_evaluator import CustomEvaluator
from colpali_engine.utils.colpali_processing_utils import process_queries
from transformers import AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_json_or_jsonl, save_json_or_jsonl


def build_model(model_path, adapter_path, processor_path):
    model = ColPali.from_pretrained(model_path, torch_dtype=torch.float32, device_map="auto").eval()
    model.load_adapter(adapter_path)
    processor = AutoProcessor.from_pretrained(processor_path)
    return model, processor


def run_retrieval(all_qa, embed_root, model, processor, device, output_key, score_key):
    retriever_evaluator = CustomEvaluator(is_multi_vector=True)

    for qa in tqdm(all_qa, total=len(all_qa)):
        doc_name = qa["doc_no"]
        question = qa["question"]
        print(question)

        embed_path = os.path.join(embed_root, f"{doc_name}.pt")
        img_emb = torch.load(embed_path, map_location="cpu").to(device)
        batch_queries = process_queries(
            processor,
            [question],
            Image.new("RGB", (448, 448), (255, 255, 255)),
        ).to(device)

        with torch.no_grad():
            query_embed = model(**batch_queries)
            scores = retriever_evaluator.evaluate(query_embed, img_emb)
            qa[score_key] = scores[0].tolist()
            top_page = torch.topk(torch.tensor(scores), len(scores[0]), dim=-1)
            print(top_page.indices.cpu().numpy())
            qa[output_key] = top_page.indices.cpu().numpy()[0].tolist()

    return all_qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="PATH/TO/QA_JSONL_OR_JSON")
    parser.add_argument("--embed_root", type=str, default="PATH/TO/EMBED_DIR")
    parser.add_argument("--output_path", type=str, default="PATH/TO/OUTPUT_JSONL_OR_JSON")
    parser.add_argument("--model_path", type=str, default="/data/user4/user7/vidore/colpaligemma-3b-mix-448-base")
    parser.add_argument("--adapter_path", type=str, default="/data/user4/user7/vidore/colpali")
    parser.add_argument("--processor_path", type=str, default="/data/user4/user7/vidore/colpali")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_key", type=str, default="colpali_pred")
    parser.add_argument("--score_key", type=str, default="scores")
    args = parser.parse_args()

    model, processor = build_model(args.model_path, args.adapter_path, args.processor_path)
    all_qa = load_json_or_jsonl(args.qa_path)
    all_qa = run_retrieval(
        all_qa,
        args.embed_root,
        model,
        processor,
        args.device,
        args.output_key,
        args.score_key,
    )
    save_json_or_jsonl(all_qa, args.output_path)


if __name__ == "__main__":
    main()

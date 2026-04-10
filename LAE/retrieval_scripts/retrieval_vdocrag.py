import argparse
import os
import sys
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity
from tqdm import tqdm
from transformers import AutoProcessor
from vdocrag.vdocretriever.modeling import VDocRetriever

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_json_or_jsonl, save_json_or_jsonl


def build_model(model_path, lora_path, device):
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = VDocRetriever.load(
        model_path,
        lora_name_or_path=lora_path,
        pooling="eos",
        normalize=True,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        use_cache=False,
    ).to(device)
    return processor, model


def get_scores(question, doc_embeddings, processor, model, device):
    queries = [f"Instruct: I’m looking for an image that answers the question.\nQuery:{question}</s>"]
    query_inputs = processor(
        queries,
        return_tensors="pt",
        padding="longest",
        max_length=256,
        truncation=True,
    ).to(device)

    with torch.no_grad():
        model_output = model(query=query_inputs, use_cache=False)
        query_embeddings = model_output.q_reps

    similarities = None
    for i in range(query_embeddings.size(0)):
        query_embedding = query_embeddings[i].unsqueeze(0)
        similarities = cosine_similarity(query_embedding, doc_embeddings.to(device))
    return similarities


def run_retrieval(all_qa, embed_root, processor, model, device, output_key):
    for qa in tqdm(all_qa, total=len(all_qa)):
        question = qa["question"]
        pdf_name = qa["doc_no"]
        embed_path = os.path.join(embed_root, f"{pdf_name}.pt")
        doc_embeddings = torch.load(embed_path, map_location="cpu")

        scores = get_scores(question, doc_embeddings, processor, model, device)
        _, sorted_indices = torch.sort(scores, descending=True)
        qa[output_key] = sorted_indices.cpu().tolist()

    return all_qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="PATH/TO/QA_JSONL_OR_JSON")
    parser.add_argument("--embed_root", type=str, default="PATH/TO/EMBED_DIR")
    parser.add_argument("--output_path", type=str, default="PATH/TO/OUTPUT_JSONL_OR_JSON")
    parser.add_argument("--model_path", type=str, default="/data/user4/user7/microsoft/Phi-3-vision-128k-instruct")
    parser.add_argument("--lora_path", type=str, default="/data/user4/user7/NTT-hil-insight/VDocRetriever-Phi3-vision")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output_key", type=str, default="vdocrag_pred")
    args = parser.parse_args()

    processor, model = build_model(args.model_path, args.lora_path, args.device)
    all_qa = load_json_or_jsonl(args.qa_path)
    all_qa = run_retrieval(all_qa, args.embed_root, processor, model, args.device, args.output_key)
    save_json_or_jsonl(all_qa, args.output_path)


if __name__ == "__main__":
    main()


 
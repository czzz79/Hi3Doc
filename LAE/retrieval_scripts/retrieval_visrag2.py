import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_json_or_jsonl, save_json_or_jsonl


def weighted_mean_pooling(hidden, attention_mask):
    attention_mask_ = attention_mask * attention_mask.cumsum(dim=1)
    s = torch.sum(hidden * attention_mask_.unsqueeze(-1).float(), dim=1)
    d = attention_mask_.sum(dim=1, keepdim=True).float()
    return s / d


@torch.no_grad()
def encode(model, tokenizer, text_or_image_list):
    if isinstance(text_or_image_list[0], str):
        inputs = {
            "text": text_or_image_list,
            "image": [None] * len(text_or_image_list),
            "tokenizer": tokenizer,
        }
    else:
        inputs = {
            "text": [""] * len(text_or_image_list),
            "image": text_or_image_list,
            "tokenizer": tokenizer,
        }
    outputs = model(**inputs)
    reps = weighted_mean_pooling(outputs.last_hidden_state, outputs.attention_mask)
    embeddings = F.normalize(reps, p=2, dim=1).detach().cpu().numpy()
    print(embeddings.shape)
    return embeddings


def build_model(model_name_or_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    return tokenizer, model


def run_retrieval(all_qa, embed_root, tokenizer, model, device, output_key):
    instruction = "Represent this query for retrieving relevant documents: "

    for qa in tqdm(all_qa, total=len(all_qa)):
        question = qa["question"]
        pdf_name = qa["doc_no"]
        embed_path = os.path.join(embed_root, f"{pdf_name}.npy")

        embeddings_doc = torch.from_numpy(np.load(embed_path)).to(device)
        embeddings_query = torch.tensor(encode(model, tokenizer, [instruction + question]), device=device)
        scores = torch.matmul(embeddings_query, embeddings_doc.T)
        print(scores)

        _, sorted_indices = torch.sort(scores, descending=True)
        qa[output_key] = sorted_indices.cpu().tolist()[0]

    return all_qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="PATH/TO/QA_JSONL_OR_JSON")
    parser.add_argument("--embed_root", type=str, default="PATH/TO/EMBED_DIR")
    parser.add_argument("--output_path", type=str, default="PATH/TO/OUTPUT_JSONL_OR_JSON")
    parser.add_argument("--model_name_or_path", type=str, default="/data/user4/user7/openbmb/VisRAG-Ret")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output_key", type=str, default="visrag_pred")
    args = parser.parse_args()

    tokenizer, model = build_model(args.model_name_or_path, args.device)
    all_qa = load_json_or_jsonl(args.qa_path)
    all_qa = run_retrieval(all_qa, args.embed_root, tokenizer, model, args.device, args.output_key)
    save_json_or_jsonl(all_qa, args.output_path)


if __name__ == "__main__":
    main()

 
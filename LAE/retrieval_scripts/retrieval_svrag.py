
import argparse
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
sys.path.append("/home/user7/doc/Self-Visual-RAG")

from LAE.cli_utils import load_json_or_jsonl, save_json_or_jsonl
from util.model_util import SVRAG_Phi


def run_retrieval(all_qa, embed_root, model_name, model_device, embed_device, output_key):
    model = SVRAG_Phi(model_name=model_name, device=model_device)

    for qa in tqdm(all_qa, total=len(all_qa)):
        doc_id = f"{qa['doc_no']}.pdf"
        question = qa["question"]
        print(question)

        embed_path = os.path.join(embed_root, doc_id.replace(".pdf", ".pt"))
        image_embeddings = torch.load(embed_path, map_location="cpu").to(embed_device)

        with torch.no_grad():
            text_embeddings = model.process_text([question]).to(embed_device)
            similarity_score = model.compute_similarity(text_embeddings, image_embeddings).detach().cpu()
            _, top_indices = torch.tensor(similarity_score).sort(descending=True)
            qa[output_key] = top_indices.cpu().numpy()[0].tolist()

        del image_embeddings, text_embeddings, top_indices
        torch.cuda.empty_cache()

    return all_qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="PATH/TO/QA_JSONL_OR_JSON")
    parser.add_argument("--embed_root", type=str, default="PATH/TO/EMBED_DIR")
    parser.add_argument("--output_path", type=str, default="PATH/TO/OUTPUT_JSONL_OR_JSON")
    parser.add_argument("--model_name", type=str, default="/data/user4/user7/puar-playground/Col-Phi-3-V")
    parser.add_argument("--model_device", type=str, default="cuda:7")
    parser.add_argument("--embed_device", type=str, default="cuda:1")
    parser.add_argument("--output_key", type=str, default="svrag_pred")
    args = parser.parse_args()

    all_qa = load_json_or_jsonl(args.qa_path)
    all_qa = run_retrieval(
        all_qa=all_qa,
        embed_root=args.embed_root,
        model_name=args.model_name,
        model_device=args.model_device,
        embed_device=args.embed_device,
        output_key=args.output_key,
    )
    save_json_or_jsonl(all_qa, args.output_path)


if __name__ == "__main__":
    main()

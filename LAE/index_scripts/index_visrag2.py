import argparse
import os
import sys
from pathlib import Path

import fitz
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from PIL import Image
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_name_list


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
    return F.normalize(reps, p=2, dim=1).detach().cpu().numpy()


def resolve_pdf_list(pdf_dir, doc_list_path):
    if not doc_list_path:
        return [os.path.join(pdf_dir, name) for name in os.listdir(pdf_dir) if name.endswith(".pdf")]

    pdf_names = load_name_list(doc_list_path, key_candidates=["doc_no", "doc_id", "pdf_name", "name"])
    pdf_paths = []
    for pdf_name in pdf_names:
        if not pdf_name.endswith(".pdf"):
            pdf_name = f"{pdf_name}.pdf"
        pdf_paths.append(os.path.join(pdf_dir, pdf_name))
    return pdf_paths


def add_pdfs(pdf_paths, output_dir, model, tokenizer, dpi):
    model.eval()
    for pdf_file_path in tqdm.tqdm(pdf_paths, total=len(pdf_paths)):
        print(f"Processing {pdf_file_path}")
        pdf_name = os.path.basename(pdf_file_path)
        doc = fitz.open(pdf_file_path)
        reps_list = []

        for page in tqdm.tqdm(doc, desc=f"Processing {pdf_name}"):
            pix = page.get_pixmap(dpi=dpi)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            reps_list.append(encode(model, tokenizer, [image]))

        final_reps = torch.cat([torch.from_numpy(reps) for reps in reps_list], dim=0)
        print(final_reps.shape)
        np.save(os.path.join(output_dir, f"{pdf_name.replace('.pdf', '')}.npy"), final_reps.cpu().numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf_dir", type=str, default="PATH/TO/PDF_DIR")
    parser.add_argument("--output_dir", type=str, default="PATH/TO/OUTPUT_DIR")
    parser.add_argument("--model_path", type=str, default="/data/user4/user7/openbmb/VisRAG-Ret")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--doc_list_path", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("emb model load begin...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    model.to(args.device)
    print("emb model load success!")

    pdf_paths = resolve_pdf_list(args.pdf_dir, args.doc_list_path)
    add_pdfs(pdf_paths, args.output_dir, model, tokenizer, args.dpi)


if __name__ == "__main__":
    main()



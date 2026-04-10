import argparse
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor
from vdocrag.vdocretriever.modeling import VDocRetriever

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_name_list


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


def get_embedding(urls, processor, model, device):
    doc_images = [Image.open(url).resize((1344, 1344)) for url in urls]
    doc_prompt = "<|image_1|>\nWhat is shown in this image?</s>"
    collated_list = [
        processor(
            doc_prompt,
            images=image,
            return_tensors="pt",
            padding="longest",
            max_length=4096,
            truncation=True,
        ).to(device)
        for image in doc_images
    ]

    doc_inputs = {
        key: torch.stack([item[key][0] for item in collated_list], dim=0)
        for key in ["input_ids", "attention_mask", "pixel_values", "image_sizes"]
    }

    with torch.no_grad():
        model_output = model(document=doc_inputs, use_cache=False)
        doc_embeddings = model_output.p_reps
    print(doc_embeddings.shape)
    return doc_embeddings


def resolve_doc_names(img_root, doc_list_path):
    if not doc_list_path:
        return sorted(os.listdir(img_root))
    return [
        name.replace(".pdf", "")
        for name in load_name_list(doc_list_path, key_candidates=["doc_no", "doc_id", "pdf_name", "name"])
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_root", type=str, default="PATH/TO/DOC_IMAGE_ROOT")
    parser.add_argument("--embed_root", type=str, default="PATH/TO/EMBED_OUTPUT_ROOT")
    parser.add_argument("--model_path", type=str, default="/data/user4/user7/microsoft/Phi-3-vision-128k-instruct")
    parser.add_argument("--lora_path", type=str, default="/data/user4/user7/NTT-hil-insight/VDocRetriever-Phi3-vision")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--doc_list_path", type=str, default=None)
    args = parser.parse_args()

    processor, model = build_model(args.model_path, args.lora_path, args.device)
    os.makedirs(args.embed_root, exist_ok=True)

    doc_names = resolve_doc_names(args.img_root, args.doc_list_path)
    for doc_name in tqdm(doc_names, total=len(doc_names)):
        all_embeds = []
        imgs_dir = os.path.join(args.img_root, doc_name)
        image_files = sorted(
            [
                os.path.join(imgs_dir, file_name)
                for file_name in os.listdir(imgs_dir)
                if file_name.lower().endswith((".jpg", ".png"))
            ],
            key=lambda path: int(re.search(r"\d+", os.path.basename(path)).group()),
        )
        print(image_files)

        for i in range(0, len(image_files), args.batch_size):
            batch_paths = image_files[i:i + args.batch_size]
            print(batch_paths)
            all_embeds.append(get_embedding(batch_paths, processor, model, args.device))

        img_emb = torch.cat(all_embeds, dim=0)
        print(img_emb.shape)
        torch.save(img_emb.cpu(), os.path.join(args.embed_root, f"{doc_name}.pt"))


if __name__ == "__main__":
    main()
    

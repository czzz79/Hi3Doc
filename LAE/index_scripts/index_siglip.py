import argparse
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_name_list


def get_embedding(batch_paths, model, processor, device):
    with torch.no_grad():
        images = [Image.open(img).convert("RGB") for img in batch_paths]
        image_inputs = processor(images=images, return_tensors="pt").to(device)
        image_embeds = model.get_image_features(**image_inputs)
        image_embeds /= image_embeds.norm(dim=1, keepdim=True)
    return image_embeds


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
    parser.add_argument("--siglip_model_name", type=str, default="/data/user4/user7/google/siglip-so400m-patch14-384")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--doc_list_path", type=str, default=None)
    args = parser.parse_args()

    model = AutoModel.from_pretrained(args.siglip_model_name).to(args.device)
    processor = AutoProcessor.from_pretrained(args.siglip_model_name)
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

        for i in range(0, len(image_files), args.batch_size):
            batch_paths = image_files[i:i + args.batch_size]
            print(batch_paths)
            all_embeds.append(get_embedding(batch_paths, model, processor, args.device))

        img_emb = torch.cat(all_embeds, dim=0)
        print(img_emb.shape)
        torch.save(img_emb.cpu(), os.path.join(args.embed_root, f"{doc_name}.pt"))


if __name__ == "__main__":
    main()
    
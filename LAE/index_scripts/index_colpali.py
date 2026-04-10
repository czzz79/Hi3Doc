import argparse
import os
import re
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor

from colpali_engine.models.paligemma_colbert_architecture import ColPali
from colpali_engine.utils.colpali_processing_utils import process_images

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_name_list


def get_colpali_embed_path(imgs_dir, output_root, model, processor, device, batch_size):
    image_files = sorted(
        [
            os.path.join(imgs_dir, file_name)
            for file_name in os.listdir(imgs_dir)
            if file_name.lower().endswith((".jpg", ".png"))
        ],
        key=lambda path: int(re.search(r"\d+", os.path.basename(path)).group()),
    )

    if not image_files:
        return None

    doc_name = os.path.basename(imgs_dir)

    class ImageDataset(torch.utils.data.Dataset):
        def __init__(self, files):
            self.files = files

        def __len__(self):
            return len(self.files)

        def __getitem__(self, idx):
            return Image.open(self.files[idx]).convert("RGB")

    dataloader = DataLoader(
        ImageDataset(image_files),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda batch: process_images(processor, batch).to(device),
    )

    all_img_embs = []
    with torch.no_grad():
        for batch_input in dataloader:
            all_img_embs.append(model(**batch_input))

    img_emb = torch.cat(all_img_embs, dim=0)
    embed_path = os.path.join(output_root, f"{doc_name}.pt")
    torch.save(img_emb.cpu(), embed_path)
    return embed_path


def worker(rank, world_size, img_root, output_root, all_docs, model_path, adapter_path, processor_path, batch_size):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    per_rank = (len(all_docs) + world_size - 1) // world_size
    docs = all_docs[rank * per_rank:(rank + 1) * per_rank]
    print(f"[GPU {rank}] 处理 {len(docs)} 个文档")

    model = ColPali.from_pretrained(model_path, torch_dtype=torch.float32, device_map={"": rank}).eval()
    model.load_adapter(adapter_path)
    processor = AutoProcessor.from_pretrained(processor_path)

    for doc_name in tqdm(docs, desc=f"GPU {rank}"):
        imgs_dir = os.path.join(img_root, doc_name)
        try:
            get_colpali_embed_path(imgs_dir, output_root, model, processor, device, batch_size)
        except Exception as exc:
            print(f"[GPU {rank}] 跳过 {doc_name}, 错误: {exc}")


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
    parser.add_argument("--output_root", type=str, default="PATH/TO/OUTPUT_ROOT")
    parser.add_argument("--model_path", type=str, default="/data/user4/user7/vidore/colpaligemma-3b-mix-448-base")
    parser.add_argument("--adapter_path", type=str, default="/data/user4/user7/vidore/colpali")
    parser.add_argument("--processor_path", type=str, default="/data/user4/user7/vidore/colpali")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--doc_list_path", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)
    all_docs = resolve_doc_names(args.img_root, args.doc_list_path)
    world_size = torch.cuda.device_count()
    print(f"检测到 {world_size} 张 GPU")

    mp.spawn(
        worker,
        args=(
            world_size,
            args.img_root,
            args.output_root,
            all_docs,
            args.model_path,
            args.adapter_path,
            args.processor_path,
            args.batch_size,
        ),
        nprocs=world_size,
    )


if __name__ == "__main__":
    main()

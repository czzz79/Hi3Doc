import argparse
import os
import re
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
sys.path.append("/home/user7/doc/Self-Visual-RAG")

from LAE.cli_utils import load_name_list
from util.model_util import SVRAG_Phi


def worker(rank, gpu_id, pdf_list, img_root, embed_root, model_name, batch_size):
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    print(f"[Rank {rank}] Using GPU {gpu_id}, processing {len(pdf_list)} pdfs")

    model = SVRAG_Phi(model_name=model_name, device=device)

    def get_embedding(batch_paths):
        with torch.no_grad():
            return model.process_image(batch_paths)

    for pdf_name in tqdm(pdf_list, desc=f"GPU {gpu_id}", position=rank):
        all_embeds = []
        imgs_dir = os.path.join(img_root, pdf_name)
        image_files = sorted(
            [
                os.path.join(imgs_dir, file_name)
                for file_name in os.listdir(imgs_dir)
                if file_name.lower().endswith((".jpg", ".png"))
            ],
            key=lambda path: int(re.search(r"\d+", os.path.basename(path)).group()),
        )

        for i in range(0, len(image_files), batch_size):
            batch_paths = image_files[i:i + batch_size]
            print(batch_paths)
            all_embeds.append(get_embedding(batch_paths))

        img_emb = torch.cat(all_embeds, dim=0)
        torch.save(img_emb.cpu(), os.path.join(embed_root, f"{pdf_name}.pt"))


def resolve_doc_names(img_root, doc_list_path):
    if not doc_list_path:
        return sorted(os.listdir(img_root))
    return [
        name.replace(".pdf", "")
        for name in load_name_list(doc_list_path, key_candidates=["doc_no", "doc_id", "pdf_name", "name"])
    ]


def parse_gpu_ids(gpu_ids):
    return [int(item.strip()) for item in gpu_ids.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_root", type=str, default="PATH/TO/DOC_IMAGE_ROOT")
    parser.add_argument("--embed_root", type=str, default="PATH/TO/EMBED_OUTPUT_ROOT")
    parser.add_argument("--model_name", type=str, default="/data/user4/user7/puar-playground/Col-Phi-3-V")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gpu_ids", type=str, default="1,2,3,4,6,7")
    parser.add_argument("--doc_list_path", type=str, default=None)
    args = parser.parse_args()

    mp.set_start_method("spawn", force=True)
    os.makedirs(args.embed_root, exist_ok=True)

    pdf_list = resolve_doc_names(args.img_root, args.doc_list_path)
    gpu_ids = parse_gpu_ids(args.gpu_ids)
    world_size = len(gpu_ids)
    pdf_splits = [pdf_list[i::world_size] for i in range(world_size)]

    processes = []
    for rank, gpu_id in enumerate(gpu_ids):
        process = mp.Process(
            target=worker,
            args=(
                rank,
                gpu_id,
                pdf_splits[rank],
                args.img_root,
                args.embed_root,
                args.model_name,
                args.batch_size,
            ),
        )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()


if __name__ == "__main__":
    main()

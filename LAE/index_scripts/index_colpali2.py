import argparse
import os
import sys
from pathlib import Path

import fitz
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

from colpali_engine.models.paligemma_colbert_architecture import ColPali
from colpali_engine.utils.colpali_processing_utils import process_images

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_name_list


def convert_from_path_pymupdf(pdf_path, dpi):
    doc = fitz.open(pdf_path)
    images = []
    zoom = dpi / 72
    mat = fitz.Matrix(zoom, zoom)
    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=mat, alpha=False)
        images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    return images


def encode_document(doc_path, doc_id, save_dir, img_save_dir, model, processor, device, batch_size, resolution, save_emb, save_img):
    page_images = convert_from_path_pymupdf(doc_path, dpi=resolution)
    if save_img:
        os.makedirs(img_save_dir, exist_ok=True)
        for page_num, page_snapshot in enumerate(page_images):
            image_path = os.path.join(img_save_dir, f"{doc_id}-{page_num + 1}.png")
            if not os.path.exists(image_path):
                page_snapshot.save(image_path)

    total_image_embeds = torch.empty((0,), device=device)
    for idx in range(0, len(page_images), batch_size):
        batch_images = process_images(processor, page_images[idx:idx + batch_size]).to(device)
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        with torch.no_grad():
            image_embeds = model(**batch_images)
        total_image_embeds = image_embeds if total_image_embeds.numel() == 0 else torch.cat((total_image_embeds, image_embeds), dim=0)

    if save_emb:
        output_path = os.path.join(save_dir, f"{doc_id}.pt")
        torch.save(total_image_embeds, output_path)
        print(f"Save Embeddings {total_image_embeds.shape} to {output_path}")


def resolve_pdf_names(document_root, doc_list_path):
    if not doc_list_path:
        return sorted(name for name in os.listdir(document_root) if name.endswith(".pdf"))
    pdf_names = load_name_list(doc_list_path, key_candidates=["doc_no", "doc_id", "pdf_name", "name"])
    return [name if name.endswith(".pdf") else f"{name}.pdf" for name in pdf_names]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--document_root", type=str, default="PATH/TO/PDF_DIR")
    parser.add_argument("--img_save_dir", type=str, default="PATH/TO/OPTIONAL_IMAGE_OUTPUT_DIR")
    parser.add_argument("--save_dir", type=str, default="PATH/TO/EMBED_OUTPUT_DIR")
    parser.add_argument("--model_path", type=str, default="/data/user4/user7/vidore/colpaligemma-3b-mix-448-base")
    parser.add_argument("--adapter_path", type=str, default="/data/user4/user7/vidore/colpali")
    parser.add_argument("--processor_path", type=str, default="/data/user4/user7/vidore/colpali")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=144)
    parser.add_argument("--save_emb", action="store_true", default=True)
    parser.add_argument("--save_img", action="store_true")
    parser.add_argument("--doc_list_path", type=str, default=None)
    args = parser.parse_args()

    model = ColPali.from_pretrained(args.model_path, torch_dtype=torch.float32, device_map="auto").eval()
    model.load_adapter(args.adapter_path)
    model.to(args.device)
    processor = AutoProcessor.from_pretrained(args.processor_path)
    os.makedirs(args.save_dir, exist_ok=True)

    pdf_names = resolve_pdf_names(args.document_root, args.doc_list_path)
    for doc_name in tqdm(pdf_names, total=len(pdf_names)):
        doc_id = doc_name.replace(".pdf", "")
        doc_path = os.path.join(args.document_root, doc_name)
        encode_document(
            doc_path=doc_path,
            doc_id=doc_id,
            save_dir=args.save_dir,
            img_save_dir=args.img_save_dir,
            model=model,
            processor=processor,
            device=args.device,
            batch_size=args.batch_size,
            resolution=args.resolution,
            save_emb=args.save_emb,
            save_img=args.save_img,
        )


if __name__ == "__main__":
    main()
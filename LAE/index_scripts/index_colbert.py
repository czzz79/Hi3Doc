import argparse
import os
import shutil
import sys
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image
from tqdm import tqdm

from colbert import Indexer
from colbert.infra import Run, RunConfig, ColBERTConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_name_list

pytesseract.pytesseract.tesseract_cmd = r"/home/user7/miniconda3/envs/jauns/bin/tesseract"


def load_txt(file_path, max_length):
    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()
    content = content.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return content[:max_length]


def extract_text_collection(pdf_path, tmp_root, max_pages, max_length):
    if os.path.exists(tmp_root):
        shutil.rmtree(tmp_root)
    os.makedirs(tmp_root, exist_ok=True)

    txt_dir = os.path.join(tmp_root, "texts")
    os.makedirs(txt_dir, exist_ok=True)

    def image_file(index):
        return os.path.join(txt_dir, f"page_{index}.png")

    def text_file(index):
        return os.path.join(txt_dir, f"page_{index}.txt")

    with pymupdf.open(pdf_path) as pdf:
        for index, page in enumerate(pdf[:max_pages]):
            txt_file = text_file(index)
            text = page.get_text("text")

            if not text.strip():
                print(f"Page {index + 1}: 无可提取文字，使用 OCR ...")
                img_file = image_file(index)
                page.get_pixmap().save(img_file)
                text = pytesseract.image_to_string(Image.open(img_file))

            with open(txt_file, "w", encoding="utf-8") as file:
                file.write(text)

    txt_list = []
    for page_idx in range(max_pages):
        current_text_file = text_file(page_idx)
        if not os.path.exists(current_text_file):
            break
        txt_list.append(load_txt(current_text_file, max_length).replace("\n", ""))
    return txt_list


def resolve_pdf_names(pdf_dir, doc_list_path):
    if not doc_list_path:
        return sorted(name for name in os.listdir(pdf_dir) if name.endswith(".pdf"))
    pdf_names = load_name_list(doc_list_path, key_candidates=["doc_no", "doc_id", "pdf_name", "name"])
    return [name if name.endswith(".pdf") else f"{name}.pdf" for name in pdf_names]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf_dir", type=str, default="PATH/TO/PDF_DIR")
    parser.add_argument("--tmp_root", type=str, default="./tmp")
    parser.add_argument("--model_path", type=str, default="/data/user4/user7/colbert-ir/colbertv2.0")
    parser.add_argument("--nranks", type=int, default=7)
    parser.add_argument("--gpus", type=int, default=7)
    parser.add_argument("--nbits", type=int, default=2)
    parser.add_argument("--max_pages", type=int, default=1000)
    parser.add_argument("--max_length", type=int, default=100000)
    parser.add_argument("--doc_list_path", type=str, default=None)
    args = parser.parse_args()

    pdf_names = resolve_pdf_names(args.pdf_dir, args.doc_list_path)
    for pdf_name in tqdm(pdf_names, total=len(pdf_names)):
        pdf_path = os.path.join(args.pdf_dir, pdf_name)
        text_collection = extract_text_collection(pdf_path, args.tmp_root, args.max_pages, args.max_length)

        with Run().context(RunConfig(nranks=args.nranks)):
            config = ColBERTConfig(
                nbits=args.nbits,
                root=args.tmp_root,
                gpus=args.gpus,
            )
            indexer = Indexer(checkpoint=args.model_path, config=config)
            indexer.index(name=pdf_name.replace(".pdf", ""), collection=text_collection)


if __name__ == "__main__":
    main()

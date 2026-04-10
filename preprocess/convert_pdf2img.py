from tqdm import tqdm
import os
import fitz  # PyMuPDF
from concurrent.futures import ProcessPoolExecutor
import argparse
from functools import partial

def convert_pdf_to_images(doc_name, doc_path, imgs_root, target_dpi):
    doc_file = os.path.join(doc_path, doc_name)
    if not doc_file.endswith('.pdf'):
        return None

    image_dir = os.path.join(imgs_root, doc_name.replace('.pdf', ''))
    os.makedirs(image_dir, exist_ok=True)

    try:
        doc = fitz.open(doc_file)

        # ===== 正确的 DPI 设置 =====
        zoom = target_dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)

        for i, page in enumerate(doc):
            image_path = os.path.join(image_dir, f'page_{i + 1}.jpg')
            # 如果文件已存在则跳过
            if os.path.exists(image_path):
                continue
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(image_path)

        doc.close()
        return f'{doc_name} ✅'

    except Exception as e:
        return f'{doc_name} ❌ Error: {e}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert PDF documents to images.')
    parser.add_argument('--doc_path', type=str, default='PATH/TO/PDF_DIRS')
    parser.add_argument('--imgs_root', type=str, default='PATH/TO/IMG_DIRS', help='Path to save output images')
    parser.add_argument('--dpi', type=int, default=300, help='Target DPI for conversion')
    parser.add_argument('--workers', type=int, default=None, help='Number of processes to use (default: all CPUs)')
    
    args = parser.parse_args()

    if not os.path.exists(args.doc_path):
        print(f"Error: doc_path {args.doc_path} does not exist.")
        exit(1)

    os.makedirs(args.imgs_root, exist_ok=True)
    
    pdf_files = [f for f in os.listdir(args.doc_path) if f.endswith('.pdf')]

    if not pdf_files:
        print(f"No PDF files found in {args.doc_path}")
        exit(0)

    # 使用 partial 包装函数以传递固定参数
    worker_func = partial(convert_pdf_to_images, doc_path=args.doc_path, imgs_root=args.imgs_root, target_dpi=args.dpi)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in tqdm(executor.map(worker_func, pdf_files), total=len(pdf_files)):
            if result:
                print(result)

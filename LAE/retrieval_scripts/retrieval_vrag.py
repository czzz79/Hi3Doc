import argparse
import copy
import os
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
sys.path.append("/home/user7/doc/dochaystacks/LLaVA-NeXT")

from LAE.cli_utils import load_json_or_jsonl, save_json_or_jsonl
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model


def build_llava(pretrained, model_name, device_map):
    os.environ["HF_HUB_ENABLE_XET"] = "0"
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    llava_model_args = {
        "multimodal": True,
        "attn_implementation": "sdpa",
    }
    tokenizer, model, image_processor, _ = load_pretrained_model(
        pretrained,
        None,
        model_name,
        device_map=device_map,
        **llava_model_args,
    )
    model.eval()
    print("llava-onevision加载完成")
    return tokenizer, model, image_processor


def llava_single_image_inference(image_path, question, tokenizer, model, image_processor, device):
    image = Image.open(image_path)
    image_tensor = process_images([image], image_processor, model.config)
    image_tensor = [_image.to(dtype=torch.float16, device=device) for _image in image_tensor]

    conv = copy.deepcopy(conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
    conv.append_message(conv.roles[1], None)
    prompt_question = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt_question,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(device)

    cont = model.generate(
        input_ids,
        images=image_tensor,
        image_sizes=[image.size],
        do_sample=False,
        temperature=0,
        max_new_tokens=4096,
    )
    return tokenizer.batch_decode(cont, skip_special_tokens=True)[0]


class CombinedSolver:
    def __init__(
        self,
        clipemb_root,
        siglipemb_root,
        openclipemb_root,
        questionemb_root,
        llava_tokenizer,
        llava_model,
        llava_image_processor,
        llava_device,
    ):
        self.clipemb_root = clipemb_root
        self.siglipemb_root = siglipemb_root
        self.openclipemb_root = openclipemb_root
        self.questionemb_root = questionemb_root
        self.llava_tokenizer = llava_tokenizer
        self.llava_model = llava_model
        self.llava_image_processor = llava_image_processor
        self.llava_device = llava_device

    def filter_with_llava(self, top_k_images, question):
        start_time = time.time()
        filtered_images = []
        for img_path in top_k_images:
            llava_prompt = f"{question} Can this image provide the answer for this question? only answer yes or no."
            answer = llava_single_image_inference(
                img_path,
                llava_prompt,
                self.llava_tokenizer,
                self.llava_model,
                self.llava_image_processor,
                self.llava_device,
            )
            if "yes" in answer.replace("only answer", "").lower():
                filtered_images.append(img_path)

        if not filtered_images:
            print("No images passed the LLaVA filter. Keeping the top-k images.")
            filtered_images = top_k_images
        return filtered_images, time.time() - start_time

    def get_combined_top_k_images(self, doc_id, imgs_dir, question_id, k, batch_size):
        start_time = time.time()
        image_paths = sorted(
            [
                os.path.join(imgs_dir, file_name)
                for file_name in os.listdir(imgs_dir)
                if file_name.lower().endswith((".jpg", ".png"))
            ],
            key=lambda path: int(re.search(r"\d+", os.path.basename(path)).group()),
        )

        questionemb_path = os.path.join(self.questionemb_root, f"{question_id}.pt")
        question_data = torch.load(questionemb_path, map_location="cpu")
        text_embeds_clip = question_data["clip"].to(self.llava_device)
        text_embeds_siglip = question_data["siglip"].to(self.llava_device)
        text_embeds_openclip = question_data["openclip"].to(self.llava_device)

        clipemb = torch.load(os.path.join(self.clipemb_root, doc_id.replace(".pdf", ".pt")), map_location="cpu")
        siglipemb = torch.load(os.path.join(self.siglipemb_root, doc_id.replace(".pdf", ".pt")), map_location="cpu")
        openclipemb = torch.load(os.path.join(self.openclipemb_root, doc_id.replace(".pdf", ".pt")), map_location="cpu")

        combined_scores = {}
        with torch.no_grad():
            for i in range(0, len(image_paths), batch_size):
                batch_paths = image_paths[i:i + batch_size]
                image_embeds_clip = clipemb[i:i + len(batch_paths)].to(self.llava_device)
                image_embeds_siglip = siglipemb[i:i + len(batch_paths)].to(self.llava_device)
                image_embeds_openclip = openclipemb[i:i + len(batch_paths)].to(self.llava_device)

                cosine_similarities_clip = torch.matmul(image_embeds_clip, text_embeds_clip).cpu().numpy().flatten()
                cosine_similarities_siglip = torch.matmul(image_embeds_siglip, text_embeds_siglip).cpu().numpy().flatten()
                cosine_similarities_openclip = (image_embeds_openclip @ text_embeds_openclip.T).squeeze().cpu().numpy().flatten()

                for idx, img_path in enumerate(batch_paths):
                    combined_scores[img_path] = (
                        cosine_similarities_clip[idx]
                        + cosine_similarities_siglip[idx]
                        + cosine_similarities_openclip[idx]
                    )
                torch.cuda.empty_cache()

        top_k_images = sorted(combined_scores, key=combined_scores.get, reverse=True)[:k]
        return top_k_images, time.time() - start_time

    def process_dataset(self, all_qa, img_root, output_key, top_k, score_batch_size):
        for qa in tqdm(all_qa, total=len(all_qa)):
            try:
                if qa.get(output_key):
                    continue

                question = qa["question"]
                question_id = qa["question_id"]
                doc_id = f"{qa['doc_no']}.pdf"
                img_dir = os.path.join(img_root, doc_id.replace(".pdf", ""))

                top_k_images, time1 = self.get_combined_top_k_images(
                    doc_id,
                    img_dir,
                    question_id,
                    top_k,
                    score_batch_size,
                )
                print(time1)
                print(top_k_images)

                filtered_images, time2 = self.filter_with_llava(top_k_images, question)
                print(time2)
                print(filtered_images)

                vrag_pred = []
                for img_path in filtered_images:
                    page_num = int(os.path.basename(img_path).split("_")[-1].split(".")[0])
                    vrag_pred.append(page_num)
                print(vrag_pred)
                print(qa.get("evidence_pages"))
                qa[output_key] = vrag_pred
            except Exception as exc:
                qa["error"] = str(exc)
                qa[output_key] = []

        return all_qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="PATH/TO/QA_JSONL_OR_JSON")
    parser.add_argument("--output_path", type=str, default="PATH/TO/OUTPUT_JSONL_OR_JSON")
    parser.add_argument("--img_root", type=str, default="PATH/TO/DOC_IMAGE_ROOT")
    parser.add_argument("--clipemb_root", type=str, default="PATH/TO/CLIP_EMBED_ROOT")
    parser.add_argument("--siglipemb_root", type=str, default="PATH/TO/SIGLIP_EMBED_ROOT")
    parser.add_argument("--openclipemb_root", type=str, default="PATH/TO/OPENCLIP_EMBED_ROOT")
    parser.add_argument("--questionemb_root", type=str, default="PATH/TO/QUESTION_EMBED_ROOT")
    parser.add_argument("--llava_pretrained", type=str, default="/data/user4/user7/lmms-lab/llava-onevision-qwen2-7b-si")
    parser.add_argument("--llava_model_name", type=str, default="llava_qwen")
    parser.add_argument("--llava_device", type=str, default="cuda")
    parser.add_argument("--llava_device_map", type=str, default="auto")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--score_batch_size", type=int, default=100)
    parser.add_argument("--output_key", type=str, default="vrag_pred")
    args = parser.parse_args()

    llava_tokenizer, llava_model, llava_image_processor = build_llava(
        args.llava_pretrained,
        args.llava_model_name,
        args.llava_device_map,
    )
    solver = CombinedSolver(
        clipemb_root=args.clipemb_root,
        siglipemb_root=args.siglipemb_root,
        openclipemb_root=args.openclipemb_root,
        questionemb_root=args.questionemb_root,
        llava_tokenizer=llava_tokenizer,
        llava_model=llava_model,
        llava_image_processor=llava_image_processor,
        llava_device=args.llava_device,
    )

    all_qa = load_json_or_jsonl(args.qa_path)
    all_qa = solver.process_dataset(
        all_qa=all_qa,
        img_root=args.img_root,
        output_key=args.output_key,
        top_k=args.top_k,
        score_batch_size=args.score_batch_size,
    )
    save_json_or_jsonl(all_qa, args.output_path)


if __name__ == "__main__":
    main()
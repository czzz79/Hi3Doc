import argparse
import os
import sys
from pathlib import Path

import open_clip
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_json_or_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="PATH/TO/QA_JSONL_OR_JSON")
    parser.add_argument("--question_root", type=str, default="PATH/TO/QUESTION_EMBED_ROOT")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--clip_model_name", type=str, default="/data/user4/user7/openai/clip-vit-large-patch14")
    parser.add_argument("--siglip_model_name", type=str, default="/data/user4/user7/google/siglip-so400m-patch14-384")
    parser.add_argument(
        "--openclip_model_name",
        type=str,
        default="local-dir:/data/user4/user7/laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup",
    )
    parser.add_argument("--openclip_pretrained", type=str, default="laion2b_s34b_b82k_augreg_soup")
    args = parser.parse_args()

    clip_model = AutoModel.from_pretrained(args.clip_model_name).to(args.device)
    clip_processor = AutoProcessor.from_pretrained(args.clip_model_name)
    siglip_model = AutoModel.from_pretrained(args.siglip_model_name).to(args.device)
    siglip_processor = AutoProcessor.from_pretrained(args.siglip_model_name)
    openclip_model, _, _ = open_clip.create_model_and_transforms(
        args.openclip_model_name,
        pretrained=args.openclip_pretrained,
    )
    openclip_model.eval().to(args.device)
    openclip_tokenizer = open_clip.get_tokenizer(args.openclip_model_name)

    os.makedirs(args.question_root, exist_ok=True)
    all_qa = load_json_or_jsonl(args.qa_path)

    with torch.no_grad():
        for qa in tqdm(all_qa, total=len(all_qa)):
            question = qa["question"]
            question_id = qa["question_id"]

            text_inputs_clip = clip_processor(
                text=[question],
                return_tensors="pt",
                truncation=True,
                max_length=77,
                padding="max_length",
            ).to(args.device)
            text_inputs_siglip = siglip_processor(
                text=[question],
                return_tensors="pt",
                truncation=True,
                max_length=64,
                padding="max_length",
            ).to(args.device)
            text_inputs_openclip = openclip_tokenizer([question]).to(args.device)

            text_embeds_clip = clip_model.get_text_features(**text_inputs_clip).squeeze(0)
            text_embeds_clip /= text_embeds_clip.norm()

            text_embeds_siglip = siglip_model.get_text_features(**text_inputs_siglip).squeeze(0)
            text_embeds_siglip /= text_embeds_siglip.norm()

            text_embeds_openclip = openclip_model.encode_text(text_inputs_openclip)
            text_embeds_openclip /= text_embeds_openclip.norm(dim=-1, keepdim=True)

            torch.save(
                {
                    "clip": text_embeds_clip.cpu(),
                    "siglip": text_embeds_siglip.cpu(),
                    "openclip": text_embeds_openclip.cpu(),
                },
                os.path.join(args.question_root, f"{question_id}.pt"),
            )
            del (
                text_inputs_clip,
                text_inputs_openclip,
                text_inputs_siglip,
                text_embeds_siglip,
                text_embeds_clip,
                text_embeds_openclip,
            )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

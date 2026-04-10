import os
import time
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def page_summary(img_root, summary_root, vllm_path, start_index):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vllm_path,
        torch_dtype=torch.float16,
        attn_implementation="flash_attention_2",
        device_map="auto"
    )

    min_pixels = 256 * 28 * 28
    max_pixels = 512 * 28 * 28
    processor = AutoProcessor.from_pretrained(vllm_path, min_pixels=min_pixels, max_pixels=max_pixels)


    tokenizer = processor.tokenizer


    tokenizer.padding_side = "left"

    batch_size = 10

    if not os.path.exists(summary_root):
        os.makedirs(summary_root, exist_ok=True)

    end_index = len(os.listdir(img_root))

    all_docs = sorted(os.listdir(img_root))
    sub_docs = all_docs[start_index:end_index]
    for doc_name in tqdm(sub_docs, total=len(sub_docs), desc="Processing docs"):

            doc_id = doc_name.replace('.pdf','')

            img_dir = os.path.join(img_root, doc_id)
            print(img_dir)
            summary_dir = os.path.join(summary_root, doc_id)

            os.makedirs(summary_dir, exist_ok=True)

            page_nums = len(os.listdir(img_dir))

            batch_ranges = [range(i + 1, min(i + batch_size + 1, page_nums + 1)) for i in range(0, page_nums, batch_size)]


            for batch_range in batch_ranges:
                time1 = time.time()
                print(batch_range)
                batch_messages = []
                for i in batch_range:
                    messages = [
                        {
                            "role": "system",
                            "content": [
                                {"type": "text", "text": """You are an expert multimodal document analyst.

For the given document page, generate a **several-sentences summary** that best describes its overall topic and key information.

Output format: 
Several sentences describing what the page is about."""}
                            ]
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"***The document page {i}*** is following:"}
                            ]
                        }
                    ]


                    img_path = os.path.join(img_dir, f"page_{i}.jpg")
                    print(img_path)
                    with Image.open(img_path) as img:
                        width, height = img.size
                        long_side = max(width, height)
                        scale = 2
                        if long_side > 6000:
                            scale = 4
                        elif long_side > 8000:
                            scale = 8
                        resized_width, resized_height = width / scale, height / scale

                    messages[1]["content"].append({
                        "type": "image",
                        "image": img_path,
                        "resized_width": resized_width,
                        "resized_height": resized_height
                    })

                    batch_messages.append(messages)

                # Preparation for batch inference
                texts = [
                    processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                    for msg in batch_messages
                ]
                image_inputs, video_inputs = process_vision_info(batch_messages)
                inputs = processor(
                    text=texts,
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(model.device)

                # Batch Inference
                generated_ids = model.generate(**inputs, max_new_tokens=512)
                generated_ids_trimmed = [
                    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_texts = processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                
                for i, txt in enumerate(output_texts, 0): 
                    txt_path = os.path.join(summary_dir, f"page_{batch_range[i]}.txt")
                    with open(txt_path, "w", encoding="utf-8") as f:
                        f.write(txt)




if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--img_root', type=str, default='PATH/TO/IMG_DIRS')
    parser.add_argument('--summary_root', type=str, default='PATH/TO/SUMMARY_DIRS')
    parser.add_argument('--vllm_path', type=str, default='PATH/TO/VLLM_PATH')
    parser.add_argument('--start_index', type=int, default=0)

    
    args = parser.parse_args()

    page_summary(args.img_root, args.summary_root, args.vllm_path, args.start_index)

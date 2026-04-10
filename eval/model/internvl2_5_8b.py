import math
import os
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

def split_model(model_name):
    device_map = {}
    world_size = torch.cuda.device_count()
    num_layers = {
        'InternVL2_5-1B': 24, 'InternVL2_5-2B': 24, 'InternVL2_5-4B': 36, 'InternVL2_5-8B': 32,
        'InternVL2_5-26B': 48, 'InternVL2_5-38B': 64, 'InternVL2_5-78B': 80}[model_name]
    # Since the first GPU will be used for ViT, treat it as half a GPU.
    num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'language_model.model.layers.{layer_cnt}'] = i
            layer_cnt += 1
    device_map['vision_model'] = 0
    device_map['mlp1'] = 0
    device_map['language_model.model.tok_embeddings'] = 0
    device_map['language_model.model.embed_tokens'] = 0
    device_map['language_model.output'] = 0
    device_map['language_model.model.norm'] = 0
    device_map['language_model.model.rotary_emb'] = 0
    device_map['language_model.lm_head'] = 0
    device_map[f'language_model.model.layers.{num_layers - 1}'] = 0

    return device_map

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    # print(target_width, target_height)
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values



class internvl2_5_8bRunner:
    def __init__(self, model_size,dataset_name, batch_size=10):
        model_path = f"/data/user4/user7/OpenGVLab/InternVL2_5-{model_size}"
        device_map = split_model(f'InternVL2_5-{model_size}')
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=True,
            # load_in_4bit=True,
            device_map=device_map).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)

        self.dataset_name = dataset_name
        self.batch_size = batch_size



    def generate(self, question, img_list):
        generation_config = dict(max_new_tokens=1024, do_sample=True)

        with torch.no_grad():
            if img_list is not None:
                pixel_values_list = [load_image(img_path, max_num=12) for img_path in img_list]

                pixel_values = torch.cat(pixel_values_list, dim=0).to(torch.bfloat16).to(self.model.device)

                response = self.model.chat(self.tokenizer, pixel_values, question, generation_config)
            else:
                response = self.model.chat(self.tokenizer, None, question, generation_config)

        return response
    

    def answer_with_batches(self, pred_pages, img_dir, question):
        if len(pred_pages) <= self.batch_size:
            print('single')
            return self.single_batch_answer(pred_pages, img_dir, question)

        all_sub_answers = []
        for i in range(0, len(pred_pages), self.batch_size):
            print('batch')
            batch_pages = pred_pages[i:i+self.batch_size]
            sub_answer = self.single_batch_answer(batch_pages, img_dir, question)
            page_list = ",".join([f"page {p}" for p in batch_pages])
            all_sub_answers.append(f"From {page_list} , the question is \"{question}\", the answer is: \"{sub_answer}\"")
        
        print(all_sub_answers)

        # Summarization prompt
        summary_prompt = """
You are a document question answering assistant.
Below are several partial answers based on ***different*** page ranges, along with the original question.
Please synthesize them into a concise, unified final answer.
- You may need to perform additional mathematical reasoning or calculations if necessary."""
        if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
            summary_prompt += '\n- Give the final answer directly'
        else:
            summary_prompt += '\n- If partial answers conflict, ***summarize reasonably***. If no answer can be found, say \'Cannot answer from the document\''


        text = summary_prompt + "\n\nHere is the question: " + question + "\nHere are partial answers:\n" + "\n".join(all_sub_answers)
        final_answer = self.generate(text, None)
        return final_answer

    def single_batch_answer(self, batch_pages, img_dir, question):
        text = ""
        img_list = []
        for page_no in batch_pages:
            text += "The page {page_no} is following:"
            text += '<image>\n'
            img_list.append(os.path.join(img_dir, f"page_{page_no}.jpg"))

        text += "Here are the page numbers and their related image contents. Now, please answer the question below:" +question


        if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
            text += '. Give the answer directly.'

        else:
            text += ". If you cannot find the answer from the document, please answer 'Cannot answer from the document.'"


        response = self.generate(text, img_list)
        print(response)
        return response

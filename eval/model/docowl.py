import os
import sys
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor

import json
import jsonlines
from tqdm import tqdm
import os
from icecream import ic
from transformers import AutoTokenizer, AutoModel
import torch
from accelerate import infer_auto_device_map, dispatch_model
from accelerate.utils import get_balanced_memory



class docowlRunner():
    def __init__(self, model_size, dataset_name, batch_size = 10):
        ckpt_path = '/home/user7/doc/mPLUG-DocOwl/DocOwl2/mPLUG/DocOwl2'

        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_path, use_fast=False)
        # Step 1: 加载模型到 CPU（延迟权重加载）
        self.model = AutoModel.from_pretrained(
            ckpt_path,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            device_map=None  # 先不指定 device_map
        )

        # Step 2: 自动推断拆分（也可以手动定制 device_map）
        max_memory = get_balanced_memory(
            self.model,
            max_memory={i: "20GiB" for i in range(torch.cuda.device_count())},  # 根据你的显卡设置
            dtype=torch.float16
        )

        device_map = infer_auto_device_map(
            self.model,
            max_memory=max_memory,
            no_split_module_classes=["LlamaDecoderLayer"]  # 这里列出不能拆开的模块类名
        )

        # Step 3: 分发模型
        self.model = dispatch_model(self.model, device_map=device_map)

        self.model.init_processor(
            tokenizer=self.tokenizer,
            basic_image_size=504,
            crop_anchors='grid_12'
        )

        self.dataset_name = dataset_name
        self.batch_size = batch_size


    def generate(self, images, query):
        messages = [{'role': 'USER', 'content': '<|image|>' * len(images) + query}]
        answer = self.model.chat(messages=messages, images=images, tokenizer=self.tokenizer)
        return answer
        



    def answer_with_batches(self, pred_pages, img_dir, question):
        if len(pred_pages) <= self.batch_size:
            print('single')
            return self.single_batch_answer(pred_pages, img_dir, question)

        all_sub_answers = []
        for i in range(0, len(pred_pages), self.batch_size):
            print('batch')
            batch_pages = pred_pages[i:i+self.batch_size]
            sub_answer = self.single_batch_answer(batch_pages, img_dir, question)
            page_list = ", ".join([f"Page {p}" for p in batch_pages])
            all_sub_answers.append(f"Answer from {page_list}: {sub_answer}")
            print(all_sub_answers)

        # Summarization prompt
        summary_prompt = """
You are a document question answering assistant.
Below are several partial answers based on different page ranges, along with the original question.
Please synthesize them into a concise, unified final answer.
- If the partial answers conflict, summarize them reasonably.
- If no answer can be found in the document, respond with: 'Cannot answer from the document.
"""
        if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
            summary_prompt += '\n- Give the final answer directly'
        summary_messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": summary_prompt},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Question: " + question},
                    {"type": "text", "text": "Partial answers:\n" + "\n".join(all_sub_answers)},
                ],
            }
        ]
        final_answer = self.generate(summary_messages)
        return final_answer

    def single_batch_answer(self, batch_pages, img_dir, question):
        images = []
        for idx, page_no in enumerate(batch_pages):
            # messages[0]["content"].append({
            #     "type": "text",
            #     "text": f"The page {page_no} is following:",
            # })
            # messages[0]["content"].append({
            #     "type": "text",
            #     "text": f"Image-{idx+1}:",
            # })


            images.append(os.path.join(img_dir, f"page_{page_no}.jpg"))
           

        response = self.generate(images, question)
        return response

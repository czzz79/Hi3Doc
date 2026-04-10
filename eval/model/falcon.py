import os
import sys
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor

sys.path.insert(0, '/home/user7/workspace1/MedRAX/FALCON')
import os
import json
import pandas as pd


from jiutian.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from jiutian.conversation import conv_templates, SeparatorStyle
from jiutian.model.builder import load_pretrained_model
from jiutian.utils import disable_torch_init
from jiutian.mm_utils import tokenizer_image_token, process_images, load_image_from_base64, get_model_name_from_path
from jiutian.eval.model_infer import JiutianHDInfer


class falconRunner():
    def __init__(self, dataset_name, batch_size = 10):

        model_path = '/data/user4/user7/renns/Falcon-8B'

        self.model_infer = JiutianHDInfer(
            model_path=model_path,
            model_base=None,
            anchors='grid_9',
            add_global_img=True,
            add_textual_crop_indicator=True,
            do_sample=False,
            temperature=1.0,
            max_new_tokens=512,
            num_beams=1,
            top_p=1.0,
            conv_mode='llama_3_2',
        )

        self.dataset_name = dataset_name
        self.batch_size = batch_size


    def generate(self, image_file, query):
        outputs = self.model_infer.inference(image_file, query)
        return outputs


    def answer_with_batches(self, pred_pages, img_dir, question):
        print(pred_pages)
        print(self.batch_size)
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
        qs = ""
        for idx, page_no in enumerate(batch_pages):
            
            qs = DEFAULT_IMAGE_TOKEN + '\n' 

            images.append(os.path.join(img_dir, f"page_{page_no}.jpg"))
        qs += question


        response = self.generate(images, qs)
        return response

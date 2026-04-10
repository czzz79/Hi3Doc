import os
import re
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLVisionBlock, Qwen2_5_VLVisionSdpaAttention, Qwen2_5_VisionPatchEmbed, Qwen2_5_VLModel, Qwen2_5_VLVisionFlashAttention2, Qwen2_5_VLSdpaAttention, Qwen2_5_VLDecoderLayer
import sys
sys.path.append('/home/user7/workspace1/MedRAX/SelfEvolvingAgent/VScan')
from qwen.model.qwen2_5_vl_custom import Qwen2_5_VLForConditionalGeneration_X, Qwen2_5_VisionTransformerPretrainedModel_X, Qwen2_5_VLVisionBlock_X, Qwen2_5_VLVisionSdpaAttention_X, Qwen2_5_VisionPatchEmbed_X, Qwen2_5_VLModel_X, Qwen2_5_VLVisionFlashAttention2_X
from qwen.model.qwen2_5_vl_my_copy import Qwen2_5_VLForConditionalGeneration_Y, Qwen2_5_VLModel_Y, Qwen2_5_VLSdpaAttention_Y, Qwen2_5_VLDecoderLayer_Y
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor



class qwen2_5LMRunner():
    def __init__(self, model_size, dataset_name, batch_size = 10):

        llm_path = f'/data/user4/user7/Qwen/Qwen2.5-{model_size}-Instruct'

        self.model = AutoModelForCausalLM.from_pretrained(
            llm_path,
            torch_dtype="auto",
            device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(llm_path)


        self.dataset_name = dataset_name
        self.batch_size = batch_size


    def generate(self, messages):
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=512
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response

    
    def choose_page_use_summary(self, pred_pages, img_root, doc_id, question):

        
        if 'MMLongBench-Doc' in img_root:
            summary_root = '/home/user7/doc/MMLongBench-Doc/data/doc_summary2'
        if 'LongDocURL' in img_root:
            summary_root = '/home/user7/doc/LongDocURL/data/doc_summary'
        if 'slideVQA' in img_root:
            summary_root = '/home/user7/doc/slideVQA/data/doc_summary'

        doc_id = doc_id.replace('.pdf', '')
        prompt = ''
        for idx, page_no in enumerate(pred_pages):

            summary_path = os.path.join(summary_root, f"{doc_id}/page_{page_no}.txt")
            if os.path.exists(summary_path):
                with open(summary_path, "r", encoding="utf-8") as f:
                    summary = f.read().strip()
                    summary = re.sub(r"\n+", "; ", summary)
                    summary = re.sub(r"\s+", " ", summary).strip()
            # messages[0]["content"].append({
            #     "type": "text",
            #     "text": f"The page{page_no} summary is following:" + summary,
            # })
            prompt += f"Image-{idx+1}:" + summary + '\n'



        prompt += question + '\n'

        # if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
        #     messages[0]["content"][-1]["text"] += '. Give the answer directly.'

        prompt += 'Select all pages that are clearly relevant to the question and return only an array, for example: [Image-1, Image-2]. DO NOT OUTPUT any reasoning process!'
        messages = [{"role": "user", "content": prompt}]

        response = ''
        response = self.generate(messages)

        return response
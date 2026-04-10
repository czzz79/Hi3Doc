import os
from transformers.models.qwen2_vl import Qwen2VLForConditionalGeneration
import sys
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor



class qwen2Runner():
    def __init__(self, model_size, dataset_name, batch_size = 10):

        vllm_path = f'/data/user4/user7/Qwen/Qwen2-VL-{model_size}-Instruct'

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            vllm_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto"
        )

        lora_path = '/data/user4/user7/MrLight/visa-7B-multi-fulldata'
        from peft import LoraConfig, get_peft_model, TaskType, PeftModel

        self.model = PeftModel.from_pretrained(self.model, lora_path)


        min_pixels = 128 * 28 * 28
        max_pixels = 640 * 28 * 28
        self.processor = AutoProcessor.from_pretrained(vllm_path, min_pixels=min_pixels, max_pixels=max_pixels)
        # print(type(self.processor))

        self.dataset_name = dataset_name
        self.batch_size = batch_size


    def generate(self, messages):
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        count = torch.sum(inputs['input_ids'] == 151655).item()
        print(count)


        try:
            with torch.no_grad():  # 防止保存计算图
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.01
                )
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                response = self.processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print("⚠️ CUDA OOM: 尝试清理缓存并返回空结果")
                torch.cuda.empty_cache()
                response = "[OOM Error: generation skipped]"
            else:
                raise e  # 不是显存不足就继续抛出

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
        messages = [{"role": "user", "content": []}]
        for idx, page_no in enumerate(batch_pages):
            # messages[0]["content"].append({
            #     "type": "text",
            #     "text": f"The page {page_no} is following:",
            # })
            # messages[0]["content"].append({
            #     "type": "text",
            #     "text": f"Image-{idx+1}:",
            # })


            messages[0]["content"].append({
                "type": "image",
                "image": os.path.join(img_dir, f"page_{page_no}.jpg"),
            })
        messages[0]["content"].append({"type": "text", "text": question})

        if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
            messages[0]["content"][-1]["text"] += '. Give the answer directly.'


        response = self.generate(messages)
        return response

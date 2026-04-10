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



class qwen2_5Runner():
    def __init__(self, model_size, dataset_name, batch_size = 10):

        vllm_path = f'/data/user4/user7/Qwen/Qwen2.5-VL-{model_size}-Instruct'

    

        # # 用qwentrain的环境
        # # lora_path = '/data/user4/user7/Qwen_doc_u_640_2/checkpoint-5000'
        # # from peft import LoraConfig, get_peft_model, TaskType, PeftModel

        # # self.model = PeftModel.from_pretrained(self.model, lora_path)


        min_pixels = 128 * 28 * 28
        max_pixels = 512 * 28 * 28
        self.processor = AutoProcessor.from_pretrained(vllm_path, min_pixels=min_pixels, max_pixels=max_pixels)
        # self.processor.tokenizer.padding_side = 'left'
        # self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eod_id
        
        print(type(self.processor))

        # self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        #     vllm_path,
        #     torch_dtype=torch.bfloat16,
        #     attn_implementation="flash_attention_2",
        #     device_map="auto"
        # )


        # Qwen2_5_VLForConditionalGeneration.forward = Qwen2_5_VLForConditionalGeneration_Y.forward
        # # Qwen2_5_VisionTransformerPretrainedModel.forward = Qwen2_5_VisionTransformerPretrainedModel_X.forward
        # # Qwen2_5_VLVisionBlock.forward = Qwen2_5_VLVisionBlock_X.forward
        # # Qwen2_5_VLVisionSdpaAttention.forward = Qwen2_5_VLVisionSdpaAttention_X.forward
        # # Qwen2_5_VLVisionFlashAttention2.forward = Qwen2_5_VLVisionFlashAttention2_X.forward
        # # Qwen2_5_VisionPatchEmbed.forward = Qwen2_5_VisionPatchEmbed_X.forward
        # Qwen2_5_VLModel.forward = Qwen2_5_VLModel_Y.forward

        # # Qwen2_5_VLModel.layer_prune = Qwen2_5_VLModel_Y.layer_prune
        # Qwen2_5_VLModel.attnweight_analyse = Qwen2_5_VLModel_Y.attnweight_analyse
        # Qwen2_5_VLModel.get_bias = Qwen2_5_VLModel_Y.get_bias
        # # Qwen2_5_VLModel.page_hidden_boost = Qwen2_5_VLModel_Y.page_hidden_boost
        # Qwen2_5_VLSdpaAttention.forward = Qwen2_5_VLSdpaAttention_Y.forward
        # Qwen2_5_VLDecoderLayer.forward = Qwen2_5_VLDecoderLayer_Y.forward


        # We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vllm_path,
            torch_dtype=torch.bfloat16,
            # attn_implementation="eager",
            # attn_implementation="sdpa",
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
        # self.model.model.layer_list = [1,2,3,4,5,6,7,8,9,10]
        # self.model.model.image_token_ratio_list = [0.95]*10

        # # # 有bug
        # self.model.image_token_ratio = 1


        self.dataset_name = dataset_name
        self.batch_size = batch_size


    def generate(self, messages, evidence_index = None):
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

                # 请使用react 环境， 接受的参数直接到forward即可
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.01,

                    # # attention bias时候用到
                    # evidence_index = evidence_index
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



    def answer_with_batches(self, pred_pages, img_dir, question,evidence_index = None):
        if len(pred_pages) < self.batch_size:
            print('single')
            if evidence_index == None:
                return self.single_batch_answer(pred_pages, img_dir, question)
            else:
                return self.single_batch_answer(pred_pages, img_dir, question, evidence_index)

        all_sub_answers = []
        for i in range(0, len(pred_pages), self.batch_size):
            print('batch')
            batch_pages = pred_pages[i:i+self.batch_size]
            sub_answer = self.single_batch_answer(batch_pages, img_dir, question)
            page_list = ", ".join([f"Page {p}" for p in batch_pages])
            all_sub_answers.append(f"Information from {page_list}: {sub_answer}")
            print(all_sub_answers)

        # Summarization prompt
#         summary_prompt = """
# You are a document question answering assistant.
# Below are several partial answers based on different page ranges, along with the original question.
# Please synthesize them into a concise, unified final answer.
# - If the partial answers conflict, summarize them reasonably.
# - If no answer can be found in the document, respond with: 'Cannot answer from the document.
# """
        if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
            summary_prompt += '\n- Give the final answer directly'
        summary_messages = [
            # {
            #     "role": "system",
            #     "content": [
            #         {"type": "text", "text": summary_prompt},
            #     ],
            # },
            # {
            #     "role": "user",
            #     "content": [
            #         {"type": "text", "text": "Question: " + question},
            #         {"type": "text", "text": "Partial answers:\n" + "\n".join(all_sub_answers)},
            #     ],
            # }
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Question: " + question},
                    {"type": "text", "text": "Extract Information:" + "\n".join(all_sub_answers)},
                ],
            }
        ]
        final_answer = self.generate(summary_messages)
        return final_answer

    def single_batch_answer(self, batch_pages, img_dir, question, evidence_index = None):
        messages = [{"role": "user", "content": []}]
        for idx, page_no in enumerate(batch_pages):
            messages[0]["content"].append({
                "type": "text",
                "text": f"The page{page_no} is following:",
            })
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

        # messages[0]["content"][-1]["text"] += '. Select images relevant to the question and return only an array, for example: [page1, page2]'

        # messages[0]["content"][-1]["text"] += '. Extract the elements in the page that are relevant to the question (e.g., paragraphs, images, tables) and describe them in detail.'


        # messages[0]["content"].append({"type": "text", "text": "The question is" + question + '. You DO NOT need to answer the question. Grounding the information in the page that are relevant to the question and parse the information in detail. If there is no information related to the question, return \"no information\"'})

        response = ''
        if evidence_index == None:
            response = self.generate(messages)
        else:
            response = self.generate(messages, evidence_index)
        return response

    def answer_with_layout_redundancy(self, pred_pages, img_root, doc_id, layout_n, question):
        page_id = pred_pages[0]

        doc_id = doc_id.replace('.pdf', '')
        image_path1 = os.path.join(img_root, f'{doc_id}_{page_id}.jpg')
        image_path2 = os.path.join(img_root, f'{doc_id}_{page_id}_masked.jpg')

        image_list = [image_path1] + [image_path2] * layout_n
 
        messages = [{"role": "user", "content": []}]
        for idx, image_path in enumerate(image_list):
            # messages[0]["content"].append({
            #     "type": "text",
            #     "text": f"The page {page_no} is following:",
            # })
            messages[0]["content"].append({
                "type": "text",
                "text": f"Image-{idx+1}:",
            })


            messages[0]["content"].append({
                "type": "image",
                "image": image_path,
            })
        messages[0]["content"].append({"type": "text", "text": question})

        # if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
        #     messages[0]["content"][-1]["text"] += '. Give the answer directly.'
        messages[0]["content"][-1]["text"] += '. Select images relevant to the question and return only an array, for example: [Image-1, Image-2]'



        response = ''
        response = self.generate(messages)

        return response
    
    def choose_page_use_img(self, pred_pages, img_dir, question):

        conversations = []
        for idx, page_no in enumerate(pred_pages):
            messages = [{"role": "user", "content": []}]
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
            messages[0]["content"].append({"type": "text", "text": question + ' Can this image provide the answer for this question? only answer yes or no.'})
            conversations.append(messages)
        
        # Preparation for batch inference
        inputs = self.processor.apply_chat_template(
            conversations,
            video_fps=1,
            add_generation_prompt=True,
            tokenize=True,
            truncation=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)


        # Batch Inference
        output_ids = self.model.generate(**inputs, max_new_tokens=128)
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
        output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        print(output_text)

        return output_text
    
    def choose_page_use_summary(self, pred_pages, img_root, doc_id, question):

        messages = [{"role": "user", "content": []}]
        if 'MMLongBench-Doc' in img_root:
            summary_root = '/home/user7/doc/MMLongBench-Doc/data/doc_summary2'
        if 'LongDocURL' in img_root:
            summary_root = '/home/user7/doc/LongDocURL/data/doc_summary'
        if 'slideVQA' in img_root:
            summary_root = '/home/user7/doc/slideVQA/data/doc_summary'

        doc_id = doc_id.replace('.pdf', '')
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
            messages[0]["content"].append({
                "type": "text",
                "text": f"Image-{idx+1}:" + summary + '\n',
            })


        messages[0]["content"].append({"type": "text", "text": question})

        # if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
        #     messages[0]["content"][-1]["text"] += '. Give the answer directly.'

        messages[0]["content"][-1]["text"] += '. Select images relevant to the question and return only an array, for example: [Image-1, Image-2]'


        response = ''
        response = self.generate(messages)

        return response
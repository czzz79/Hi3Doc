import os
import sys
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor

sys.path.insert(0, '/home/user7/workspace1/MedRAX/LLaVA')
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path



class llava_1_5Runner():
    def __init__(self, dataset_name, batch_size = 10):

        model_path = '/data/user4/user7/liuhaotian/llava-v1.5-7b'

        model_name = get_model_name_from_path(model_path)
        self.tokenizer, self.model, self.image_processor, context_len = load_pretrained_model(model_path, None, model_name)

        self.temperature = 0
        self.top_p = None
        self.num_beams = 1

        self.dataset_name = dataset_name
        self.batch_size = batch_size


    def generate(self, prompt, images):
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        # image = Image.open(os.path.join(args.image_folder, image_file)).convert('RGB')
        image_tensor = process_images([images], self.image_processor, self.model.config)[0]

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=image_tensor.unsqueeze(0).half().cuda(),
                image_sizes=None,
                do_sample=True if self.temperature > 0 else False,
                temperature=self.temperature,
                top_p=self.top_p,
                num_beams=self.num_beams,
                # no_repeat_ngram_size=3,
                max_new_tokens=1024,
                use_cache=True)

        outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()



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
        qs = ""
        for idx, page_no in enumerate(batch_pages):
            if self.model.config.mm_use_im_start_end:
                qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n'
            else:
                qs = DEFAULT_IMAGE_TOKEN + '\n' 

            images.append(os.path.join(img_dir, f"page_{page_no}.jpg"))
        qs += question

        conv = conv_templates['vicuna_v1'].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        response = self.generate(prompt, images)
        return response

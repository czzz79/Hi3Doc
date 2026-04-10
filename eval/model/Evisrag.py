import os
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

def evidence_promot_grpo(query):
    return f"""You are an AI Visual QA assistant. I will provide you with a question and several images. Please follow the four steps below:

Step 1: Observe the Images
First, analyze the question and consider what types of images may contain relevant information. Then, examine each image one by one, paying special attention to aspects related to the question. Identify whether each image contains any potentially relevant information.
Wrap your observations within <observe></observe> tags.

Step 2: Record Evidences from Images
After reviewing all images, record the evidence you find for each image within <evidence></evidence> tags.
If you are certain that an image contains no relevant information, record it as: [i]: no relevant information(where i denotes the index of the image).
If an image contains relevant evidence, record it as: [j]: [the evidence you find for the question](where j is the index of the image).

Step 3: Reason Based on the Question and Evidences
Based on the recorded evidences, reason about the answer to the question.
Include your step-by-step reasoning within <think></think> tags.

Step 4: Answer the Question
Provide your final answer based only on the evidences you found in the images.
Wrap your answer within <answer></answer> tags.
Avoid adding unnecessary contents in your final answer, like if the question is a yes/no question, simply answer "yes" or "no".
If none of the images contain sufficient information to answer the question, respond with <answer>insufficient to answer</answer>.

Formatting Requirements:
Use the exact tags <observe>, <evidence>, <think>, and <answer> for structured output.
It is possible that none, one, or several images contain relevant evidence.
If you find no evidence or few evidences, and insufficient to help you answer the question, follow the instruction above for insufficient information.

Question and images are provided below. Please follow the steps as instructed.
Question: {query}
"""

class EVisRAGRunner():
    def __init__(self,  dataset_name, batch_size = 10):

        model_path = f"/data/user4/user7/openbmb/EVisRAG-7B"

        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, padding_side='left')
        
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=4,
            dtype="bfloat16",
            limit_mm_per_prompt={"image":5, "video":0},
        )

        self.sampling_params = SamplingParams(
            temperature=0.1,
            repetition_penalty=1.05,
            max_tokens=2048,
        )

        self.dataset_name = dataset_name
        self.batch_size = batch_size


    def generate(self, messages):
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, _ = process_vision_info(messages)

        msg_input = [{
            "prompt": prompt,
            "multi_modal_data": {"image": image_inputs},
        }]

        output_texts = self.llm.generate(msg_input,
            sampling_params=self.sampling_params,
        )


        return output_texts[0].outputs[0].text



    def answer_with_batches(self, pred_pages, img_dir, question):
        if len(pred_pages) <= self.batch_size:
            print('single')
            return self.single_batch_answer(pred_pages, img_dir, question)

        return None

    def single_batch_answer(self, batch_pages, img_dir, question):
        imgs = [os.path.join(img_dir, f"page_{p}.jpg") for p in batch_pages]
        input_prompt = evidence_promot_grpo(question)

        content = [{"type": "text", "text": input_prompt}]
        for imgP in imgs:
            content.append({
                "type": "image",
                "image": imgP
            })
        msg = [{
                "role": "user",
                "content": content,
            }]


        return self.generate(msg)

import base64
import mimetypes
import os
import time
import openai

class gptRunner():

    def __init__(self, model_name,pf_name, dataset_name, batch_size=10):

        if pf_name == 'uiui':
            api_key = "sk-XXXXXXXXXX"
            base_url = "https://XXXX/v1"
        if pf_name =='kl':
            api_key = "sk-XXXXXXXXXX
            base_url = "https://XXXX/v1"
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

        self.model_name = model_name
        self.dataset_name = dataset_name
        self.batch_size = batch_size

    def encode_image_base64_gpt(self,image_path):
        # 自动判断图片 MIME 类型（如 image/png, image/jpeg）
        mime_type, _ = mimetypes.guess_type(image_path)
        if not mime_type or not mime_type.startswith("image/"):
            raise ValueError("不是有效的图片文件")

        with open(image_path, "rb") as image_file:
            encoded_bytes = base64.b64encode(image_file.read())
            encoded_str = encoded_bytes.decode('utf-8')
            return f"data:{mime_type};base64,{encoded_str}"

    
    def generate(self, messages, max_retries=5, wait_seconds=5):
        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0
                )
                return response.choices[0].message.content
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as e:
                print(f"⚠️ 请求失败（第 {attempt} 次）：{e.__class__.__name__}: {e}")
                if attempt < max_retries:
                    print(f"⏳ 等待 {wait_seconds} 秒后重试...")
                    time.sleep(wait_seconds)
                else:
                    raise RuntimeError(f"❌ 连续 {max_retries} 次失败，终止请求")
            except Exception as e:
                print(f"❌ 发生非预期异常: {e}")
                raise

    def answer_with_batches(self, pred_pages, img_dir, question):
        if len(pred_pages) <= self.batch_size:
            return self.single_batch_answer(pred_pages, img_dir, question)

        all_sub_answers = []
        for i in range(0, len(pred_pages), self.batch_size):
            batch_pages = pred_pages[i:i+self.batch_size]
            sub_answer = self.single_batch_answer(batch_pages, img_dir, question)
            page_list = ", ".join([f"Page {p}" for p in batch_pages])
            all_sub_answers.append(f"Answer from {page_list}: {str(sub_answer)}")

        # 汇总
        summary_prompt = """
You are a document question answering assistant.
You will be given several partial answers from different page batches and the original question.
Please synthesize them into a single, concise, final answer to the question.
If there are contradictions, resolve them logically.
If none can answer, reply with 'Cannot answer from the document.'
"""
#         summary_prompt = """
# You are a document question answering assistant.
# You will be given the original question and several partial answers generated from different page ranges.

# Your task:

# 1. Review all partial answers carefully.
# 2. Identify which parts of the question are supported by the partial answers and which are not.
# 3. If partial answers conflict, summarize the differences explicitly.
# 4. If no relevant support is found in any partial answers, treat it as "Cannot answer from the document."
# 5. Always output in the following structure:

# [info gather]: Summarize what information each partial answer provides that is relevant to the question. Note if any partial answers contain misleading or unrelated but similar terms.

# [answerable]: State whether the question can be answered based on the combined partial answers, using the same criteria as before (missing data, unavailable references, time-sensitive data, contradictions).

# [reasoning step]: Explain step by step how you evaluated the partial answers, checked for conflicts, and determined answerability.

# [final answer]: Provide the final answer if possible, otherwise respond with "Cannot answer from the document."
# """
        if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
            # summary_prompt += '\n- Give the final answer directly'
            summary_prompt = """
You will be given several partial answers from different page batches and the original question.
Please synthesize them into a single, concise, final answer to the question.
Answer **only the final answer** concisely. 
**Do not repeat the question or context.**
For example:
    Question: What is the Starting sample for POL? 
    Answer: 2060."""

        summary_user_content = [
            {"type": "text", "text": "The question is: " + question},
            {"type": "text", "text": "The partial answers are:\n" + "\n".join(all_sub_answers)},
        ]

        messages = [
            {"role": "system", "content": [{"type": "text", "text": summary_prompt}]},
            {"role": "user", "content": summary_user_content}
        ]
        final_answer = self.generate(messages)
        return final_answer



    def single_batch_answer(self, batch_pages, img_dir, question):
            system_prompt = """
You are a document question answering assistant.
You will be given several document page images and a question.

Your task:
1. Answer the question directly based on the document pages only.
2. If the answer cannot be found, return "Cannot answer from the document."

Always give your final answer as either the extracted information or "Cannot answer from the document."
"""    
            if 'dude' in self.dataset_name.lower() or 'slide' in self.dataset_name.lower():
                system_prompt = """
You will be given several document page images and a question.
Your task: Answer the question directly based on the document pages only.
Answer **only the final answer** concisely. 
**Do not repeat the question or context.**
For example:
    Question: What is the Starting sample for POL? 
    Answer: 2060."""
            user_content = []
            for page_no in batch_pages:
                user_content.append({
                    "type": "text",
                    "text": f"The page {page_no} is following:",
                })
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": self.encode_image_base64_gpt(os.path.join(img_dir, f"page_{page_no}.jpg"))
                    },
                })
            user_content.append({"type": "text", "text": "The question is: " + question})

            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": user_content}
            ]


            response = self.generate(messages)
            return response

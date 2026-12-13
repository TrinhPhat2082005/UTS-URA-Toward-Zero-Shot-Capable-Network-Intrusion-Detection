"""Report writer: Qwen3-VL-32B-Instruct in bfloat16, greedy decoding. Takes the prompt and the five images."""
import re
import time

import config

# CJK characters and full-width forms. Their tokens are suppressed, because reports are in English only.
_CJK_RE = re.compile("[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")


def cjk_token_ids(tokenizer):
    out = []
    for i in range(len(tokenizer)):
        try:
            s = tokenizer.decode([i], skip_special_tokens=True)
        except Exception:
            continue
        if _CJK_RE.search(s):
            out.append(i)
    return out


class VLMRunner:
    def __init__(self, model_id=config.VLM_MODEL_ID):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=config.VLM_MIN_PIXELS,
                                                       max_pixels=config.VLM_MAX_PIXELS)
        self.suppress = cjk_token_ids(self.processor.tokenizer)

    def generate(self, system_prompt, user_prompt, image_paths):
        """Returns (report text, seconds of generation)."""
        from qwen_vl_utils import process_vision_info
        content = [{"type": "text", "text": user_prompt}] + [{"type": "image", "image": p} for p in image_paths]
        messages = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                    {"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos, padding=True,
                                return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=config.VLM_MAX_NEW_TOKENS, do_sample=False,
                                      suppress_tokens=self.suppress)
        seconds = time.perf_counter() - t0
        report = self.processor.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        del inputs, out
        self.torch.cuda.empty_cache()
        return report, seconds

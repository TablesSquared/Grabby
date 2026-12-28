import re

import cv2
import numpy as np

BOX = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


class ColorLocator:
    """Test stand-in: finds red, blue, green or yellow things without a model."""

    HUES = {"red": [(0, 10), (170, 180)], "yellow": [(20, 35)], "green": [(40, 85)], "blue": [(95, 130)]}

    def find(self, img, item):
        name = next((c for c in self.HUES if c in item.lower().split()), None)
        if not name:
            return None
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = sum(cv2.inRange(hsv, (lo, 120, 50), (hi, 255, 255)) for lo, hi in self.HUES[name])
        n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.medianBlur(mask, 5))
        if n < 2:
            return None
        x, y, w, h, area = stats[1 + int(np.argmax(stats[1:, 4]))]
        return (x, y, x + w, y + h) if area > 200 else None


class LocateAnything:
    def __init__(self, cfg):
        self.cfg = cfg["locate"]
        self.model = None

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

        name = self.cfg["model"]
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        self.proc = AutoProcessor.from_pretrained(name, trust_remote_code=True)
        conf = AutoConfig.from_pretrained(name, trust_remote_code=True)
        # [cheesecake] The default "magi" and flash attention need extra packages
        conf._attn_implementation = "sdpa"
        conf.text_config._attn_implementation = "sdpa"
        conf.vision_config._attn_implementation = "sdpa"
        extra = {}
        if self.cfg["four_bit"]:
            extra["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["vision_model", "mlp1", "lm_head"],
            )
        self.model = AutoModel.from_pretrained(
            name, config=conf, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map={"": 0}, **extra
        ).eval()

    def ask(self, img, item):
        import torch
        from PIL import Image

        self.load()
        item = re.sub(r"[<>\n]", " ", item)
        pic = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        # [cheesecake] Full 1280x720 overfills 8 GB
        pic.thumbnail((800, 800))
        # [cheesecake] The "single instance" prompt boxes something even when the item is absent
        text = f"Locate all the instances that match the following description: {item}."
        msg = [{"role": "user", "content": [{"type": "image", "image": pic}, {"type": "text", "text": text}]}]
        prompt = self.proc.py_apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        images, videos = self.proc.process_vision_info(msg)
        x = self.proc(text=[prompt], images=images, videos=videos, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(
                pixel_values=x["pixel_values"].to(torch.bfloat16),
                input_ids=x["input_ids"],
                attention_mask=x["attention_mask"],
                image_grid_hws=x.get("image_grid_hws"),
                tokenizer=self.tok,
                max_new_tokens=128,
                use_cache=True,
                # [cheesecake] "hybrid" gave wrong and repeated boxes with sdpa + 4-bit
                generation_mode="slow",
                do_sample=False,
                verbose=False,
            )
        return out[0] if isinstance(out, tuple) else out

    def find(self, img, item):
        m = BOX.search(self.ask(img, item))
        if not m:
            return None
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (int(v) / 1000 * s for v, s in zip(m.groups(), (w, h, w, h)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return int(x1), int(y1), int(x2), int(y2)


def make_locator(cfg):
    kind = cfg["locate"]["backend"]
    if kind == "color":
        return ColorLocator()
    if kind == "locateanything":
        return LocateAnything(cfg)
    raise ValueError(f"Unknown locate backend: {kind}")

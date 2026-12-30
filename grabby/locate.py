import re

import cv2
import numpy as np

BOX = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")
PART = re.compile(r"<ref>(.*?)</ref>|" + BOX.pattern)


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
        return tuple(int(v) for v in (x, y, x + w, y + h)) if area > 200 else None

    def find_all(self, img, items):
        return [(i, box) for i in items if (box := self.find(img, i))]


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

    def ask(self, img, items, tokens=128):
        import torch
        from PIL import Image

        self.load()
        # [cheesecake] </c> is the model's own separator for several items
        item = "</c>".join(re.sub(r"[<>\n]", " ", i) for i in items)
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
                max_new_tokens=tokens,
                use_cache=True,
                # [cheesecake] "hybrid" gave wrong and repeated boxes with sdpa + 4-bit
                generation_mode="slow",
                do_sample=False,
                verbose=False,
            )
        return out[0] if isinstance(out, tuple) else out

    def find(self, img, item):
        m = BOX.search(self.ask(img, [item]))
        return self._pixels(img, m.groups()) if m else None

    def find_all(self, img, items):
        """Every instance of every item: [(item, box)]."""
        found = []
        # [cheesecake] Short lists, so a long answer is not cut off
        for i in range(0, len(items), 5):
            part, label = items[i : i + 5], None
            for m in PART.finditer(self.ask(img, part, 512)):
                if m[1] is not None:
                    label = m[1].strip()
                elif label and (box := self._pixels(img, m.groups()[1:])) and (label, box) not in found:
                    found.append((label, box))
        return found

    def _pixels(self, img, numbers):
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (int(v) / 1000 * s for v, s in zip(numbers, (w, h, w, h)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return int(x1), int(y1), int(x2), int(y2)


def _same(a, b):
    """Shared area over total area of two boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both + 1e-9)


class Owl:
    """OWLv2: finds anything by name, with a score for each box."""

    def __init__(self, cfg):
        self.cfg = cfg["locate"]
        self.model = self._seen = None

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        name, gpu = self.cfg["owl_model"], torch.cuda.is_available()
        self.device, self.kind = ("cuda", torch.float16) if gpu else ("cpu", torch.float32)

        def get(local):
            self.proc = Owlv2Processor.from_pretrained(name, use_fast=True, local_files_only=local)
            return Owlv2ForObjectDetection.from_pretrained(name, dtype=self.kind, local_files_only=local)

        try:
            # [cheesecake] Works without internet once downloaded
            model = get(True)
        except OSError:
            model = get(False)
        self.model = model.to(self.device).eval()

    def _look(self, img):
        """What the model sees in the picture. The last picture is kept, so other names are quick."""
        import torch
        from PIL import Image

        if self._seen is None or self._seen[0].shape != img.shape or not np.array_equal(self._seen[0], img):
            pic = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            x = self.proc(images=pic, return_tensors="pt")["pixel_values"].to(self.device, self.kind)
            grid, _ = self.model.image_embedder(pixel_values=x)
            flat = grid.reshape(1, -1, grid.shape[-1])
            # [cheesecake] Boxes are parts of a square with the picture in its top left corner
            box = self.model.box_predictor(flat, grid)[0].float().cpu().numpy() * max(img.shape[:2])
            box = np.c_[box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2]
            self._seen = img.copy(), flat, box.clip(0, [img.shape[1], img.shape[0]] * 2)
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return self._seen[1:]

    def scored(self, img, items, least=None):
        """[(item, score, box)], best first."""
        import torch

        self.load()
        least = self.cfg["confidence"] if least is None else least
        with torch.no_grad():
            flat, boxes = self._look(img)
            words = self.proc(text=[[f"a photo of a {i}" for i in items]], return_tensors="pt").to(self.device)
            names = self.model.owlv2.get_text_features(**words)
            names = names / names.norm(dim=-1, keepdim=True)
            score = self.model.class_predictor(flat, names[None])[0][0].float().sigmoid().cpu().numpy()
        found = []
        for n, k in sorted(np.argwhere(score >= least).tolist(), key=lambda q: -score[q[0], q[1]]):
            box = tuple(int(v) for v in boxes[n])
            if min(box[2] - box[0], box[3] - box[1]) >= self.cfg["min_size"] and all(_same(box, b) < 0.5 for _, _, b in found):
                found.append((items[k], float(score[n, k]), box))
        return found

    def find_all(self, img, items):
        return [(i, box) for i, _, box in self.scored(img, items)]

    def find(self, img, item):
        return next((box for _, box in self.find_all(img, [item])), None)


def make_locator(cfg):
    kind = cfg["locate"]["backend"]
    if kind == "owl":
        return Owl(cfg)
    if kind == "color":
        return ColorLocator()
    if kind == "locateanything":
        return LocateAnything(cfg)
    raise ValueError(f"Unknown locate backend: {kind}")

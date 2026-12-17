"""Offline BF16 readers for the original InternVL-HF and Qwen2.5 checkpoints.

Call encode on batches with either one image per example or no images.
Images are supplied separately, so a path in a chat placeholder is never read.
"""
import os
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


MODELS = {
    "internvl3_2b": "internvl",
    "internvl35_8b": "internvl",
    "qwen25vl3b": "qwen2_5_vl",
}


def _qwen_patch_projection(model):
    """Same pre-cut, non-overlapping patch optimization used by the Qwen3 worker."""
    patch = model.model.visual.patch_embed
    conv = patch.proj
    if not (isinstance(conv, torch.nn.Conv3d) and conv.groups == 1
            and conv.kernel_size == conv.stride and conv.padding == (0, 0, 0)
            and conv.dilation == (1, 1, 1)):
        raise ValueError("Unexpected Qwen2.5 vision projection")
    weight = conv.weight.flatten(1)

    def project(hidden_states):
        x = hidden_states.reshape(-1, weight.shape[1]).to(weight.dtype)
        return torch.nn.functional.linear(x, weight, conv.bias)

    with torch.inference_mode():
        sample = torch.randn(8, weight.shape[1], generator=torch.Generator().manual_seed(4535))
        sample = sample.to(weight.dtype)
        expected = torch.nn.functional.conv3d(
            sample.float().reshape(-1, *conv.weight.shape[1:]), conv.weight.cpu().float(),
            conv.bias.cpu().float() if conv.bias is not None else None, stride=conv.stride
        ).flatten(1)
        torch.testing.assert_close(project(sample.to(weight.device)).float().cpu(), expected,
                                   atol=0.01, rtol=0.006)
    patch.forward = project


class SmallReader:
    def __init__(self, key, base):
        kind = MODELS[key]
        base = Path(base)
        if not (base / "config.json").is_file():
            raise FileNotFoundError(base / "config.json")
        self.key = key
        options = {}
        if kind == "qwen2_5_vl":
            options.update(min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28)
            torch.backends.cuda.enable_cudnn_sdp(False)
        self.processor = AutoProcessor.from_pretrained(
            base, local_files_only=True, trust_remote_code=False, **options
        )
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            base, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda").eval()
        if self.model.config.model_type != kind:
            raise ValueError(f"Expected {kind} for {key}, got {self.model.config.model_type}")
        if kind == "qwen2_5_vl" and os.getenv("QWEN25_LINEAR_PATCH", "1") == "1":
            _qwen_patch_projection(self.model)
        print("loaded", key, type(self.model).__name__, type(self.processor).__name__,
              "image_size", getattr(self.processor.image_processor, "size", None), flush=True)

    def encode(self, messages_list, images_list, add_generation_prompt):
        images = list(images_list or [])
        if not messages_list or len(images) not in (0, len(messages_list)):
            raise ValueError("Separate batches with and without an image")
        texts = []
        for messages in messages_list:
            count = sum(part.get("type") == "image"
                        for msg in messages if isinstance(msg["content"], list)
                        for part in msg["content"])
            if count != int(bool(images)):
                raise ValueError("Chat placeholders and supplied images disagree")
            texts.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                enable_thinking=False
            ))
        enc = self.processor(text=texts, images=images or None,
                             padding=True, return_tensors="pt")
        if enc.input_ids.shape != enc.attention_mask.shape or enc.input_ids.size(0) != len(texts):
            raise ValueError("Unexpected token batch")
        if not enc.attention_mask[:, -1].all():
            raise ValueError("Assistant suffix must be left padded")
        return enc

    @torch.inference_mode()
    def logits(self, enc, n):
        if not 0 < n < enc.input_ids.size(1):
            raise ValueError(f"Invalid answer length {n}")
        enc = enc.to(self.model.device)
        logits = self.model(**enc, use_cache=False, logits_to_keep=n+1).logits
        if logits.size(1) < n+1:
            raise ValueError("Truncated assistant suffix")
        return logits[:, -n-1:-1].float()

    @torch.inference_mode()
    def generate(self, enc):
        if enc.input_ids.size(0) != 1:
            raise ValueError("Expected a single generation request")
        enc = enc.to(self.model.device)
        answer = self.model.generate(**enc, max_new_tokens=128, do_sample=False,
                                     num_beams=1, pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(answer[0, enc.input_ids.size(1):],
                                     skip_special_tokens=True).strip()


def load(key, base):
    return SmallReader(key, base)

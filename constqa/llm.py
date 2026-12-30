"""The language model that writes the answers. It runs on this computer; no text is sent anywhere."""
import threading

# Qwen3-4B-Instruct-2507 already shrunk to 4 bits per weight: 2.7 GB instead of 8 GB, so it fits a laptop GPU.
MODEL = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
REVISION = "f12db89cd5156e090618dded9b4367f23f8f3b33"


class LocalLLM:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("An NVIDIA GPU with about 4 GB of memory is needed to run the language model.")
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        # use_kernels=False: do not download extra compiled code, so the app also works offline.
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False
        ).eval()
        self.lock = threading.Lock()  # one answer at a time: the GPU has no room for two

    def __call__(self, system: str, user: str, max_new_tokens: int = 200) -> str:
        import torch

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(0)
        with self.lock, torch.inference_mode():
            out = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, max_length=None, do_sample=False, temperature=None, top_p=None, top_k=None
            )
        return self.tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()

"""Local HuggingFace Transformers + PyTorch backend (MPS / CUDA / CPU)."""

from __future__ import annotations

import time
from typing import Any

from continuum_eval.backends.base import GenerationResult, LocalBackend


class TransformersLocalBackend(LocalBackend):
    """Local PyTorch/Transformers backend for checkpoints not converted to MLX."""

    backend_name = "transformers"

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "auto",
        trust_remote_code: bool = True,
    ) -> None:
        super().__init__(model_id=model_id)
        self.device = device
        self.trust_remote_code = trust_remote_code
        self._model: Any = None
        self._tokenizer: Any = None
        self._resolved_device: str = "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.device == "auto":
            if torch.cuda.is_available():
                self._resolved_device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self._resolved_device = "mps"
            else:
                self._resolved_device = "cpu"
        else:
            self._resolved_device = self.device

        dtype = torch.float16 if self._resolved_device in ("cuda", "mps") else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=self.trust_remote_code
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            trust_remote_code=self.trust_remote_code,
        ).to(self._resolved_device)
        self._model.eval()

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        self._ensure_loaded()
        import torch

        tok = self._tokenizer
        if getattr(tok, "chat_template", None) is not None:
            prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"

        inputs = tok(prompt, return_tensors="pt").to(self._resolved_device)
        prompt_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": tok.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - t0
        new_ids = out_ids[0][prompt_len:]
        text = tok.decode(new_ids, skip_special_tokens=True)
        return GenerationResult(
            text=text,
            latency_s=elapsed,
            prompt_tokens=prompt_len,
            completion_tokens=int(len(new_ids)),
        )

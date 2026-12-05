"""Optional AirLLM local inference provider.

AirLLM (https://github.com/lyogavin/airllm) runs large LLMs on small VRAM by
streaming one model layer at a time from SSD/disk to the GPU. It keeps no
weights resident between tokens, so a 6 GB card can load models far larger than
its VRAM — at the cost of disk-bound latency (seconds per token).

This module is intentionally optional: ``airllm`` itself is a lazy import that
only happens when ``FOOTBALL_LLM_PROVIDER=airllm`` is set and a provider is
constructed. The default HTTP-provider path (llama.cpp, NIM, OpenRouter,
custom) is completely unchanged.
"""
from __future__ import annotations

from typing import Optional

from .llm import ProviderError


class AirLLMProvider:
    """Wrap AirLLM for local, layer-streamed LLM inference.

    The model is loaded once on construction. ``generate`` runs a single
    forward-pass generation and returns the decoded text. Every token reads the
    full split model from the configured shard path, so latency is dominated by
    SSD read speed, not GPU compute.
    """

    def __init__(
        self,
        model_id: str,
        compression: Optional[str] = None,
        shard_path: Optional[str] = None,
        prefetching: bool = True,
        device: str = "cuda:0",
    ) -> None:
        self.model_id = model_id
        self.compression = compression
        self.shard_path = shard_path
        self.prefetching = prefetching
        self.device = device
        self._model = None
        self._load_error: Optional[str] = None

    def _ensure_loaded(self) -> None:
        """Lazy-load the AirLLM model on first use.

        The import and model load are deferred to first use so that the module
        can be imported without pulling in heavy PyTorch/transformers
        dependencies.
        """
        if self._model is not None:
            return
        if self._load_error is not None:
            raise ProviderError(f"AirLLM provider failed to load: {self._load_error}")

        try:
            import torch
        except ImportError as exc:
            self._load_error = (
                "AirLLM provider requires PyTorch with CUDA. "
                "Install the CUDA wheel and set FOOTBALL_YOLO_DEVICE=cuda:0 "
                "(or auto)."
            )
            raise ProviderError(self._load_error) from exc

        if not torch.cuda.is_available():
            self._load_error = (
                "AirLLM provider requires a CUDA device. FOOTBALL_LLM_PROVIDER=airllm "
                "was set but no CUDA device is available."
            )
            raise ProviderError(self._load_error)

        try:
            from airllm import AutoModel  # type: ignore
        except ImportError as exc:
            self._load_error = (
                "AirLLM provider requested (FOOTBALL_LLM_PROVIDER=airllm) but the "
                "airllm package is not installed. Install it with "
                "``pip install airllm`` in the Football Studio environment, or unset "
                "FOOTBALL_LLM_PROVIDER to use an HTTP provider such as llama.cpp."
            )
            raise ProviderError(self._load_error) from exc

        try:
            kwargs: dict = {}
            if self.compression in {"4bit", "8bit"}:
                kwargs["compression"] = self.compression
            if self.shard_path:
                kwargs["layer_shards_saving_path"] = self.shard_path
            if not self.prefetching:
                kwargs["prefetching"] = False
            self._model = AutoModel.from_pretrained(self.model_id, **kwargs)
        except Exception as exc:  # noqa: BLE001 - surface provider setup failures clearly
            self._load_error = (
                f"AirLLM provider could not load model {self.model_id}: {exc}"
            )
            raise ProviderError(self._load_error) from exc

    def list_models(self) -> list[dict]:
        """Return the single loaded model in OpenAI-compatible shape."""
        self._ensure_loaded()
        return [{"id": self.model_id, "status": "loaded"}]

    def generate(self, prompt: str, max_new_tokens: int = 2400) -> str:
        """Generate text for ``prompt`` and return the decoded completion."""
        self._ensure_loaded()
        assert self._model is not None
        try:
            tokenizer = self._model.tokenizer
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                return_attention_mask=False,
                truncation=True,
                max_length=1024,
                padding=False,
            )
            input_ids = inputs["input_ids"].to(self._model.device)
            generation_output = self._model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                return_dict_in_generate=True,
            )
            return tokenizer.decode(generation_output.sequences[0])
        except Exception as exc:  # noqa: BLE001 - generation failures are provider errors
            raise ProviderError(f"AirLLM generation failed: {exc}") from exc

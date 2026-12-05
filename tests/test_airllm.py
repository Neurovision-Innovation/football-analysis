"""AirLLM provider tests (airllm is mocked; no model is downloaded)."""
import sys
import unittest
from unittest.mock import MagicMock, patch

from backend.airllm_provider import AirLLMProvider
from backend.llm import ProviderError


class _FakeTensor:
    def to(self, device):
        return self


class _FakeTokenizer:
    def __call__(self, prompt, **kwargs):
        return {"input_ids": _FakeTensor()}

    def decode(self, sequences):
        return "AirLLM generated response."


class _FakeModel:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.device = "cuda:0"

    def generate(self, input_ids, **kwargs):
        class _Seq:
            sequences = [[1, 2, 3, 4, 5]]
        return _Seq()


class AirLLMProviderTests(unittest.TestCase):
    def test_missing_airllm_raises_clear_provider_error(self):
        with patch.dict(sys.modules, {"airllm": None}):
            provider = AirLLMProvider(model_id="Qwen/Qwen3-4B-Instruct")
            with self.assertRaises(ProviderError) as ctx:
                provider.list_models()
        self.assertIn("airllm package is not installed", str(ctx.exception))
        self.assertIn("pip install airllm", str(ctx.exception))

    def test_no_cuda_raises_provider_error(self):
        with patch.object(__import__("torch").cuda, "is_available", return_value=False):
            provider = AirLLMProvider(model_id="Qwen/Qwen3-4B-Instruct")
            with self.assertRaises(ProviderError) as ctx:
                provider.list_models()
        self.assertIn("CUDA device", str(ctx.exception))

    def test_list_models_and_generate_with_mocked_model(self):
        # Bypass _load() entirely by directly setting _model
        provider = AirLLMProvider.__new__(AirLLMProvider)
        provider.model_id = "Qwen/Qwen3-4B-Instruct"
        provider.compression = "4bit"
        provider.shard_path = "data/airllm-shards"
        provider.prefetching = True
        provider.device = "cuda:0"
        provider._model = _FakeModel()
        provider._load_error = None

        models = provider.list_models()
        self.assertEqual(models, [{"id": "Qwen/Qwen3-4B-Instruct", "status": "loaded"}])
        text = provider.generate("Review this match.", max_new_tokens=50)
        self.assertEqual(text, "AirLLM generated response.")


if __name__ == "__main__":
    unittest.main()

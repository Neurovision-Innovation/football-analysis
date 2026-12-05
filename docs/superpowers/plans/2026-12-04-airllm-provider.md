# AirLLM Provider Integration Plan

> **For agentic workers:** Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional AirLLM local inference provider so the Football Studio coach can run large LLMs on the 6 GB VRAM Windows server by streaming model layers from SSD to GPU, alongside the existing llama.cpp HTTP provider.

**Architecture:** AirLLM is a Python library (not an HTTP server). A new `backend/airllm_provider.py` module wraps it with a class that lazily imports `airllm`, loads a configured model once, and exposes `list_models()` and `generate()` methods matching the patterns used by `backend/llm.py`. Configuration is via environment variables (`FOOTBALL_LLM_PROVIDER=airllm`, `FOOTBALL_AIRLLM_MODEL`, etc.). The existing `/api/llm/models` and `/api/llm/report` endpoints use AirLLM directly when the env var is set; otherwise they behave exactly as before (HTTP proxy to llama.cpp/NIM/OpenRouter/custom). No model is downloaded during tests; airllm is mocked.

**Tech Stack:** Python 3.12, PyTorch 2.11+cu128 (already installed), airllm (optional pip install), transformers, FastAPI backend, Node frontend (unchanged), unittest.

**Spec:** User request to investigate and implement AirLLM on Windows + 6 GB VRAM + SSD, and explain correlation with llama.cpp.

## Global Constraints

- Never commit credentials, weights, or footage.
- CUDA must fail loudly when requested and unavailable.
- AirLLM is optional and gated behind `FOOTBALL_LLM_PROVIDER=airllm`; the default provider path (HTTP proxy) is unchanged.
- No model download during tests; airllm is mocked.
- AirLLM is documented as disk-bound and slow (seconds per token); not for interactive chat.
- llama.cpp remains the recommended provider for interactive use on this hardware.

## Review Focus

- `FOOTBALL_LLM_PROVIDER=airllm` with `airllm` not installed must fail with a clear import error, not silently fall back.
- `FOOTBALL_LLM_PROVIDER=airllm` without `FOOTBALL_AIRLLM_MODEL` must fail at startup with a clear message.
- AirLLM generate must validate the prompt and return text; empty/invalid responses must raise `ProviderError`.
- AirLLM layer shards require SSD space; the config must validate that `FOOTBALL_AIRLLM_SHARD_PATH` (if set) is a writable directory.
- llama.cpp correlation: AirLLM streams all layers from disk per token (slow), llama.cpp keeps quantized weights in RAM and offloads selected layers to GPU (faster).

---

### Task 1: AirLLM provider module

**Files:**
- Create: `backend/airllm_provider.py`
- Test: `tests/test_airllm.py`

**Interfaces:**
- Produces `class AirLLMProvider` with:
  - `__init__(model_id: str, compression: str | None, shard_path: str | None, prefetching: bool, device: str = "cuda:0")`
  - `list_models() -> list[dict]` returns `[{"id": model_id, "status": "loaded"}]`
  - `generate(prompt: str, max_new_tokens: int) -> str` returns generated text
  - Raises `ProviderError` (imported from `backend.llm`) on any failure
- Lazily imports `airllm` only when constructed; import failure raises `ProviderError` with install instructions.
- Validates CUDA availability on construction; raises `ProviderError` if unavailable.

- [ ] **Step 1: Write the failing test**

```python
def test_airllm_provider_missing_package_raises_clear_error():
    with patch.dict(sys.modules, {"airllm": None}):
        with pytest.raises(ProviderError, match="airllm"):
            AirLLMProvider(model_id="Qwen/Qwen3-4B-Instruct")
```

- [ ] **Step 2: Run test to verify it fails** — `pytest tests/test_airllm.py -v` → FAIL with `ImportError` / `NameError`
- [ ] **Step 3: Implement `AirLLMProvider`** in `backend/airllm_provider.py` — lazy import, CUDA check, model load, generate
- [ ] **Step 4: Run test to verify it passes** — `pytest tests/test_airllm.py -v` → PASS
- [ ] **Step 5: Commit**

### Task 2: AirLLM configuration and startup validation

**Files:**
- Modify: `backend/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Adds to `Settings`:
  - `llm_provider: str = ""` (empty = HTTP proxy default, `"airllm"` = AirLLM direct)
  - `airllm_model: str = ""`
  - `airllm_compression: str | None = None` (one of `None`, `"4bit"`, `"8bit"`)
  - `airllm_shard_path: Path | None = None`
  - `airllm_prefetching: bool = True`
- `__post_init__` validates: if `llm_provider == "airllm"`, then `airllm_model` must be non-empty; compression must be `None`/`"4bit"`/`"8bit"`; shard_path if set must be an existing writable directory.

- [ ] **Step 1: Write the failing test** — config validation for missing model, bad compression, missing shard path
- [ ] **Step 2: Run test to verify it fails**
- [ ] **Step 3: Implement config fields and validation**
- [ ] **Step 4: Run test to verify it passes**
- [ ] **Step 5: Commit**

### Task 3: Wire AirLLM into the LLM endpoints

**Files:**
- Modify: `backend/llm.py`
- Test: `tests/test_llm.py` (add AirLLM path test with mock)

**Interfaces:**
- When `Settings.from_env().llm_provider == "airllm"`:
  - `list_models(provider)` ignores `provider.base_url` and calls `AirLLMProvider.list_models()`
  - `write_report(options)` ignores `provider.base_url` and calls `AirLLMProvider.generate()` with the composed prompt, then parses the JSON report as before
- When not airllm, behavior is unchanged (existing HTTP proxy tests must still pass).

- [ ] **Step 1: Write the failing test** — airllm endpoint path returns models and report using mocked provider
- [ ] **Step 2: Run test to verify it fails**
- [ ] **Step 3: Implement airllm branch in `llm.py`**
- [ ] **Step 4: Run test to verify it passes** — all `test_llm.py` tests pass
- [ ] **Step 5: Commit**

### Task 4: AirLLM server integration and docs

**Files:**
- Modify: `backend/server.py` (health endpoint reports `airllm` provider when active)
- Modify: `README.md` (AirLLM section + llama.cpp correlation table)
- Modify: `docs/verification-evidence.md` (AirLLM investigation results)

**Interfaces:**
- Health endpoint includes `"llm_provider": settings.llm_provider or "http-proxy"` and `"airllm_model": settings.airllm_model` when airllm mode.
- README documents env vars, disk/RAM requirements, speed trade-off, and correlation with llama.cpp.

- [ ] **Step 1: Write the failing test** — health reports airllm provider fields (add to `tests/test_server.py`)
- [ ] **Step 2: Run test to verify it fails**
- [ ] **Step 3: Implement server health fields and README/docs updates**
- [ ] **Step 4: Run test to verify it passes**
- [ ] **Step 5: Commit**

"""LLM client wrapper with configurable backends and bounded retry handling."""

import logging
import time
from typing import Any, cast

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import (
    HF_DEVICE,
    HF_MAX_NEW_TOKENS,
    HF_MODEL_NAME,
    HF_TEMPERATURE,
    HF_TOP_P,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT,
    MODEL_NAME,
    OLLAMA_BASE_URL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_REPEAT_PENALTY,
    OLLAMA_TEMPERATURE,
    OLLAMA_TOP_P,
    USE_HUGGINGFACE,
)

logger = logging.getLogger(__name__)

try:  # pragma: no cover - dependency selection is environment-specific
    import langchain_ollama as _langchain_ollama_module

    _OllamaLLM: type[Any] = _langchain_ollama_module.OllamaLLM
except ImportError:  # pragma: no cover - legacy fallback
    from langchain_community import llms as _langchain_community_llms_module

    _OllamaLLM = _langchain_community_llms_module.Ollama

OllamaLLM: type[Any] = _OllamaLLM

_llm_instance: Any = None


def reset_llm_cache() -> None:
    """Clear the process-local LLM instance, e.g. after configuration changes."""
    global _llm_instance
    _llm_instance = None


def get_llm() -> Any:
    """Get the configured process-local LLM instance, creating it lazily."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = create_huggingface_llm(HF_MODEL_NAME) if USE_HUGGINGFACE else create_llm()
    return _llm_instance


def create_llm() -> Any:
    """Construct the Ollama client without making a network call at import/init time."""
    logger.info("Configuring Ollama model %s at %s", MODEL_NAME, OLLAMA_BASE_URL)
    return cast(Any, OllamaLLM)(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=OLLAMA_TEMPERATURE,
        timeout=LLM_TIMEOUT,
        num_predict=OLLAMA_NUM_PREDICT,
        top_p=OLLAMA_TOP_P,
        repeat_penalty=OLLAMA_REPEAT_PENALTY,
        num_ctx=OLLAMA_NUM_CTX,
    )


def _validate_max_retries(max_retries: int) -> int:
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 1:
        raise ValueError("max_retries must be a positive integer")
    return max_retries


def call_llm(system_prompt: str, user_prompt: str, max_retries: int | None = None) -> str:
    """Call the configured LLM backend with bounded retries for transient errors."""
    retries = _validate_max_retries(LLM_MAX_RETRIES if max_retries is None else max_retries)
    if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
        raise TypeError("system_prompt and user_prompt must be strings")

    llm = get_llm()
    if USE_HUGGINGFACE:
        return _call_huggingface_with_retry(llm, system_prompt, user_prompt, retries)
    return _call_ollama_with_retry(llm, system_prompt, user_prompt, retries)


def _is_timeout_error(error: Exception) -> bool:
    message = str(error).lower()
    return "timeout" in message or "timed out" in message


def _retry_delay(attempt: int, base_delay: float = 1.0, max_delay: float = 8.0) -> float:
    """Return capped exponential backoff delay for a zero-based attempt index."""
    return min(base_delay * (2**attempt), max_delay)


def _call_ollama_with_retry(
    llm: Any, system_prompt: str, user_prompt: str, max_retries: int
) -> str:
    """Invoke Ollama, retrying transient timeout failures only."""
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    for attempt in range(max_retries):
        try:
            response = llm.invoke(messages)
            return _extract_response_text(response)
        except Exception as exc:
            if not _is_timeout_error(exc):
                raise
            if attempt == max_retries - 1:
                raise TimeoutError(
                    f"Ollama failed to respond after {max_retries} attempts due to timeout"
                ) from exc
            delay = _retry_delay(attempt)
            logger.warning(
                "Ollama timeout on attempt %d/%d; retrying in %.1fs",
                attempt + 1,
                max_retries,
                delay,
            )
            time.sleep(delay)

    raise RuntimeError("Ollama retry loop exited unexpectedly")


def _format_hf_prompt(system_prompt: str, user_prompt: str) -> str:
    """Format prompts for instruction-oriented HuggingFace models."""
    return f"System: {system_prompt.strip()}\n\nUser: {user_prompt.strip()}\n\nAssistant:"


def _call_huggingface_with_retry(
    llm: Any, system_prompt: str, user_prompt: str, max_retries: int
) -> str:
    """Invoke HuggingFace, retrying transient timeout failures only."""
    prompt = _format_hf_prompt(system_prompt, user_prompt)
    for attempt in range(max_retries):
        try:
            return _extract_response_text(llm.invoke(prompt))
        except Exception as exc:
            if not _is_timeout_error(exc):
                raise
            if attempt == max_retries - 1:
                raise TimeoutError(
                    f"HuggingFace failed to respond after {max_retries} attempts due to timeout"
                ) from exc
            delay = _retry_delay(attempt)
            logger.warning(
                "HuggingFace timeout on attempt %d/%d; retrying in %.1fs",
                attempt + 1,
                max_retries,
                delay,
            )
            time.sleep(delay)

    raise RuntimeError("HuggingFace retry loop exited unexpectedly")


def _extract_response_text(response: Any) -> str:
    """Normalize LLM responses to plain text."""
    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, str):
            return content.strip()
        if content is None:
            return ""
        return str(content).strip()
    return str(response).strip()


def create_huggingface_llm(model_name: str | None = None) -> Any:
    """Create the optional HuggingFace text-generation backend."""
    resolved_model = model_name or HF_MODEL_NAME
    try:
        from langchain_huggingface import HuggingFacePipeline
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    except ImportError as exc:
        raise ImportError(
            "HuggingFace support requires transformers, torch, and langchain-huggingface. "
            "Install the optional dependencies before setting USE_HUGGINGFACE=true."
        ) from exc

    device = _resolve_hf_device(torch, HF_DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(resolved_model)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    torch_dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        resolved_model,
        torch_dtype=torch_dtype,
        trust_remote_code=False,
    )
    if device != "cpu":
        model.to(device)

    text_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=HF_MAX_NEW_TOKENS,
        temperature=HF_TEMPERATURE,
        do_sample=HF_TEMPERATURE > 0,
        top_p=HF_TOP_P,
        repetition_penalty=OLLAMA_REPEAT_PENALTY,
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=text_pipeline)


def _resolve_hf_device(torch_module: Any, requested: str) -> str:
    """Resolve a requested HuggingFace device, falling back safely for auto."""
    resolved = (requested or "auto").strip().lower()
    if resolved != "auto":
        if resolved == "cuda" and not torch_module.cuda.is_available():
            raise RuntimeError("HF_DEVICE=cuda was requested but CUDA is unavailable")
        if resolved == "mps":
            backend = getattr(getattr(torch_module, "backends", None), "mps", None)
            if backend is None or not backend.is_available():
                raise RuntimeError("HF_DEVICE=mps was requested but MPS is unavailable")
        if resolved not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"Unsupported HF_DEVICE: {requested}")
        return resolved

    if torch_module.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch_module, "backends", None), "mps", None)
    if mps and mps.is_available():
        return "mps"
    return "cpu"


def call_huggingface_llm(
    system_prompt: str, user_prompt: str, max_retries: int | None = None
) -> str:
    """Call the HuggingFace backend directly when it is enabled."""
    if not USE_HUGGINGFACE:
        raise RuntimeError(
            "HuggingFace support is disabled. Set USE_HUGGINGFACE=true to enable it."
        )
    retries = _validate_max_retries(LLM_MAX_RETRIES if max_retries is None else max_retries)
    return _call_huggingface_with_retry(get_llm(), system_prompt, user_prompt, retries)

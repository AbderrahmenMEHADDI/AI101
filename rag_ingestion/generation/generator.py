"""
Generator
=========
Modular LLM generation layer with multiple backends.

Architecture
------------

    BaseGenerator          (abstract interface)
        │
        ├── OllamaGenerator    (default — local)
        └── OpenAICompatibleGenerator (e.g. llama-server)

The backend is selected by ``config.GENERATOR_BACKEND``:
    "ollama"  →  OllamaGenerator
    "openai-compatible" → OpenAICompatibleGenerator

Usage
-----
    from rag_ingestion.generation.generator import get_generator
    gen = get_generator()
    result = gen.generate("Your full prompt here")
"""

import logging
import json
import os
import time
from urllib.request import Request, urlopen
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional

from ..core import config
from ..retrieval.retriever import RetrievalResult
from .prompt_builder import BuiltPrompt

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────────────────────

class GenerationResult:
    """Structured container for generated text and telemetry metrics."""
    def __init__(
        self,
        text: str,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        duration_ms: float = 0.0,
        tokens_per_sec: float = 0.0,
    ):
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.duration_ms = duration_ms
        self.tokens_per_sec = tokens_per_sec


class BaseGenerator(ABC):
    """Abstract interface for LLM text generation backends."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text response."""
        ...

    def generate_with_metrics(self, prompt: str) -> GenerationResult:
        """Generate text response and return structured GenerationResult with telemetry."""
        t0 = time.perf_counter()
        text = self.generate(prompt)
        duration_ms = (time.perf_counter() - t0) * 1000
        return GenerationResult(text=text, duration_ms=duration_ms)

    def generate_from_prompt(self, prompt: BuiltPrompt) -> GenerationResult:
        """Generate from a built prompt using this backend's prompt format."""
        return self.generate_with_metrics(prompt.full_prompt)

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier."""
        ...


class OpenAICompatibleGenerator(BaseGenerator):
    """Use an OpenAI-compatible local server, such as llama-server."""

    @property
    def model_name(self) -> str:
        return os.getenv("COURSE_MODEL", "local")

    def generate(self, prompt: str) -> str:
        return self._generate([{"role": "user", "content": prompt}])

    def generate_from_prompt(self, prompt: BuiltPrompt) -> GenerationResult:
        messages = [
            {"role": "system", "content": prompt.system.strip()},
            {"role": "user", "content": f"CONTEXT:\n{prompt.context}\n\nQUESTION:\n{prompt.question}"},
        ]
        start = time.perf_counter()
        text = self._generate(messages)
        return GenerationResult(text=text, duration_ms=(time.perf_counter() - start) * 1000)

    def _generate(self, messages: list[dict[str, str]]) -> str:
        url = os.getenv("COURSE_CHAT_URL", "http://127.0.0.1:18081/v1/chat/completions")
        payload = {"model": self.model_name, "temperature": config.TEMPERATURE,
                   "max_tokens": config.MAX_OUTPUT_TOKENS,
                   "messages": messages}
        request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=config.GENERATION_TIMEOUT) as response:
            result = json.load(response)["choices"][0]["message"]["content"].strip()
        if not result:
            raise RuntimeError("Model server returned an empty response")
        return result


class OllamaGenerator(BaseGenerator):
    """
    Generate answers using a locally running Ollama model.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
    ):
        self._model = model or config.GENERATION_MODEL
        self._temperature = temperature if temperature is not None else config.TEMPERATURE
        self._max_tokens = max_tokens or config.MAX_OUTPUT_TOKENS
        self._timeout = timeout or config.GENERATION_TIMEOUT
        self._enable_thinking = enable_thinking if enable_thinking is not None else config.ENABLE_THINKING

    @property
    def model_name(self) -> str:
        return f"ollama:{self._model}"

    def generate(self, prompt: str) -> str:
        res = self.generate_with_metrics(prompt)
        return res.text

    def generate_with_metrics(self, prompt: str) -> GenerationResult:
        try:
            import ollama  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "ollama package not installed.\n"
                "Install with: pip install ollama\n"
                "Then: ollama pull " + self._model
            ) from exc

        logger.debug(
            "Generating with Ollama model='%s' temp=%.2f max_tokens=%d thinking=%s",
            self._model, self._temperature, self._max_tokens, self._enable_thinking,
        )

        options: Dict[str, Any] = {
            "temperature": self._temperature,
            "num_predict": self._max_tokens,
        }

        t0 = time.perf_counter()
        try:
            response = ollama.generate(
                model=self._model,
                prompt=prompt,
                options=options,
            )
            wall_ms = (time.perf_counter() - t0) * 1000
            answer = response.get("response", "").strip()

            # Clean up thinking tags if present in answer and thinking is disabled
            if not self._enable_thinking and "<think>" in answer:
                if "</think>" in answer:
                    answer = answer.split("</think>")[-1].strip()

        except Exception as exc:
            raise RuntimeError(
                f"Ollama generation failed for model '{self._model}': {exc}\n"
                "Make sure Ollama is running (ollama serve) and the model is pulled."
            ) from exc

        if not answer:
            raise RuntimeError(
                f"Ollama returned an empty response (model='{self._model}')."
            )

        # Extract Ollama native telemetry
        prompt_tokens = response.get("prompt_eval_count", 0)
        output_tokens = response.get("eval_count", 0)
        eval_duration_ns = response.get("eval_duration", 0)

        if eval_duration_ns > 0 and output_tokens > 0:
            duration_sec = eval_duration_ns / 1e9
            tokens_per_sec = output_tokens / duration_sec
            duration_ms = duration_sec * 1000
        else:
            duration_ms = wall_ms
            tokens_per_sec = (output_tokens / (wall_ms / 1000)) if wall_ms > 0 else 0.0

        return GenerationResult(
            text=answer,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            duration_ms=round(duration_ms, 1),
            tokens_per_sec=round(tokens_per_sec, 2),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_generator() -> BaseGenerator:
    """
    Return the configured generator backend.

    Controlled by ``config.GENERATOR_BACKEND`` / ``GENERATOR_BACKEND`` env var.
    Valid values: "ollama" (default), "openai-compatible".
    """
    backend = config.GENERATOR_BACKEND.lower().strip()

    if backend == "ollama":
        return OllamaGenerator()
    elif backend == "openai-compatible":
        return OpenAICompatibleGenerator()
    else:
        raise ValueError(
            f"Unknown GENERATOR_BACKEND='{backend}'. "
            "Valid options: 'ollama', 'openai-compatible'."
        )


# ─────────────────────────────────────────────────────────────────────────────
# High-level convenience function (used by API and RAGPipeline)
# ─────────────────────────────────────────────────────────────────────────────

def generate_answer(
    question: str,
    chunks: List[RetrievalResult],
) -> Dict[str, Any]:
    """
    Build a prompt from chunks and generate a grounded answer.

    This function is the backwards-compatible entry point used by ``api.py``.
    For new code, prefer using ``RAGPipeline.answer()`` directly.

    Returns
    -------
    dict
        {
            "answer"   : str,
            "sources"  : list[dict],
            "model"    : str,
            "grounded" : bool,
        }
    """
    from .context_builder import ContextBuilder
    from .prompt_builder import PromptBuilder

    sources = [c.to_dict() for c in chunks]

    context = ContextBuilder().build(chunks)
    prompt = PromptBuilder().build(context.text, question)

    try:
        gen = get_generator()
        answer = gen.generate_from_prompt(prompt).text
        return {
            "answer": answer,
            "sources": sources,
            "model": gen.model_name,
            "grounded": True,
        }
    except Exception as exc:
        logger.error("Generation failed: %s", exc)
        # Provide context as fallback rather than returning nothing
        fallback = (
            f"⚠️ **Generation failed:** {exc}\n\n"
            "**Retrieved context (generation unavailable):**\n\n"
            + context.text
        )
        return {
            "answer": fallback,
            "sources": sources,
            "model": "fallback",
            "grounded": False,
        }

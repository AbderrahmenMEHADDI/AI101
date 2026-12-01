"""Generation components, imported on demand."""
from importlib import import_module

_EXPORTS = {
    "generate_answer": ".generator", "get_generator": ".generator",
    "BaseGenerator": ".generator", "OllamaGenerator": ".generator",
    "OpenAICompatibleGenerator": ".generator", "ContextBuilder": ".context_builder",
    "PromptBuilder": ".prompt_builder",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __name__), name)

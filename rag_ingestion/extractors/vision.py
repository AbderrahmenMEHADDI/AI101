"""Describe images using a configured local vision server."""
import base64
import json
import re
from collections import Counter
from urllib.request import Request, urlopen


PROMPT = ("Describe the visible diagrams, graphs, charts, images and labels for document retrieval. "
          "For graphs include readable nodes, edges and weights only when unambiguous. "
          "Do not claim arrowheads or edge direction unless they are clearly visible. "
          "Say when labels or connections cannot be read. Do not invent missing details. "
          "If there are no meaningful visuals, reply NO_VISUAL.")


def describe_image(image, mime, model, url, backend="ollama", timeout=900):
    encoded = base64.b64encode(image).decode("ascii")
    if backend == "llama":
        payload = {"model": model, "temperature": 0, "max_tokens": 256, "repeat_penalty": 1.15, "messages": [{"role": "user",
            "content": [{"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}]}]}
        endpoint = url.rstrip("/") + "/v1/chat/completions"
    elif backend == "ollama":
        payload = {"model": model, "stream": False, "messages": [{"role": "user", "content": PROMPT, "images": [encoded]}]}
        endpoint = url.rstrip("/") + "/api/chat"
    else:
        raise ValueError(f"Unsupported vision backend: {backend}")
    request = Request(endpoint, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    description = (data["choices"][0]["message"]["content"] if backend == "llama" else data["message"]["content"]).strip()
    if not description:
        raise ValueError("Vision model returned an empty description")
    return "" if description.upper().strip(" .") == "NO_VISUAL" else description


def has_repetition(description):
    """Catch generation loops without assuming the description is otherwise correct."""
    sentences = [re.sub(r"\s+", " ", s.casefold()).strip() for s in re.split(r"(?<=[.!?])\s+", description)]
    counts = Counter(s for s in sentences if len(s) >= 20)
    return any(count >= 3 for count in counts.values())

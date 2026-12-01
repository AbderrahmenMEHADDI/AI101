"""Read saved notebook content without executing code."""
import json


def text_value(value):
    return value if isinstance(value, str) else "".join(value or [])


def text_outputs(cell):
    for output in cell.get("outputs", []):
        kind = output.get("output_type")
        if kind == "stream":
            text = text_value(output.get("text", ""))
        elif kind in {"execute_result", "display_data"}:
            text = text_value(output.get("data", {}).get("text/plain", ""))
        elif kind == "error":
            text = ": ".join(str(output.get(key, "")) for key in ("ename", "evalue") if output.get(key))
        else:
            continue
        if text.strip():
            yield text


def cells(path):
    for number, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"], 1):
        yield number, cell

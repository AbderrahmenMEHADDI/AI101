"""Classify extracted records by their known source and extraction method."""


def classify_record(unit_kind, method):
    if method == "cell_output":
        return "notebook_output"
    if method == "code":
        return "code"
    if method == "vision":
        return "visual_description"
    if method == "ocr":
        return "ocr_text"
    if unit_kind == "cell":
        return "notebook_text"
    return "text"

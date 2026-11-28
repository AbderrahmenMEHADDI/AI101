"""Retrieval components, loaded only when their dependencies are needed."""


def retrieve(*args, **kwargs):
    from .retriever import retrieve as implementation
    return implementation(*args, **kwargs)


def rerank(*args, **kwargs):
    from .reranker import rerank as implementation
    return implementation(*args, **kwargs)

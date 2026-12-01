"""Build the SQLite full-text query used by both course search paths."""

import re


STOPWORDS = frozenset(
    "a an the is are am was were do does did how what which who why of for to in on "
    "and or with me you i it its from as by at this that explain please my can could would should".split()
)
ACRONYM_PHRASES = {
    "bfs": "breadth first",
    "dfs": "depth first",
    "csp": "constraint satisfaction",
}


def build_fts_query(question: str) -> str:
    """Quote up to 40 distinct search terms and add course-specific phrases."""
    question = re.sub(r"\ba\s*[*∗]", "astar heuristic evaluation", question.casefold())
    terms = list(dict.fromkeys(term for term in re.findall(r"\w+", question) if term not in STOPWORDS))[:40]
    phrases = [ACRONYM_PHRASES[term] for term in terms if term in ACRONYM_PHRASES]
    return " OR ".join(f'"{term}"' for term in terms + phrases)

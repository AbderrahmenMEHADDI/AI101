"""Build a student-only lexical index and fuse it with Qdrant rankings."""
import hashlib
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from ..storage.index_course import read_student_chunks


def file_digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def index_metadata(index_path):
    path = Path(index_path).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return dict(db.execute("SELECT key,value FROM metadata"))


def build_lexical_index(records, destination, collection):
    """Publish a fresh, snapshot-bound SQLite FTS index atomically."""
    records, destination = Path(records), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Index already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = file_digest(records)
    fd, tmp = tempfile.mkstemp(prefix=".lexical-", suffix=".sqlite", dir=destination.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(tmp)) as db:
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.executemany("INSERT INTO metadata VALUES (?,?)", [("collection", collection), ("records_sha256", digest)])
            db.execute("CREATE VIRTUAL TABLE passages USING fts5(chunk_id UNINDEXED, doc_id UNINDEXED, location UNINDEXED, content_type UNINDEXED, method UNINDEXED, chunk_type UNINDEXED, content, tokenize='porter unicode61')")
            count = 0
            for chunk in read_student_chunks(records):
                db.execute("INSERT INTO passages VALUES (?,?,?,?,?,?,?)", (chunk.chunk_id, chunk.doc_id, chunk.metadata["location"], chunk.metadata.get("content_type"), chunk.metadata.get("method"), chunk.chunk_type, chunk.content))
                count += 1
            if not count:
                raise ValueError("No student-approved records found")
            if file_digest(records) != digest:
                raise ValueError("Records changed while indexing; retry with an unchanged snapshot")
            db.commit()
        # Hard link prevents overwriting an index created concurrently.
        os.link(tmp, destination)
        return count
    finally:
        os.unlink(tmp)


def lexical_search(question, index_path, collection, limit=20, records=None, doc_id_filter=None, chunk_type_filter=None):
    """Return ordered payloads from the snapshot-bound student lexical index."""
    if limit < 1:
        raise ValueError("limit must be positive")
    path = Path(index_path).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        if metadata.get("collection") != collection:
            raise ValueError("Lexical index belongs to a different Qdrant collection")
        if records is not None and metadata.get("records_sha256") != file_digest(records):
            raise ValueError("Lexical index does not match the specified records snapshot")
        terms = list(dict.fromkeys(re.findall(r"\w+", question.casefold())))[:40]
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"' for term in terms)
        sql = "SELECT chunk_id,doc_id,location,content_type,method,chunk_type,content FROM passages WHERE passages MATCH ?"
        params = [expression]
        if doc_id_filter is not None:
            sql += " AND doc_id = ?"
            params.append(doc_id_filter)
        if chunk_type_filter is not None:
            sql += " AND chunk_type = ?"
            params.append(chunk_type_filter)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        rows = db.execute(sql, params).fetchall()
    return [{"chunk_id": chunk_id, "doc_id": doc_id, "chunk_type": chunk_type, "content": content,
             "page": max(0, int(location.split()[-1]) - 1), "metadata": {"location": location, "audience": "student", "content_type": content_type, "method": method}}
            for chunk_id, doc_id, location, content_type, method, chunk_type, content in rows]


def reciprocal_rank_fusion(rankings, limit, k=60):
    """Combine ranked lists of objects with chunk_id, without mixing score scales."""
    if limit < 1 or k < 0:
        raise ValueError("limit must be positive and k non-negative")
    combined = {}
    for ranking in rankings:
        seen = set()
        for rank, item in enumerate(ranking, 1):
            if not item.chunk_id or item.chunk_id in seen:
                continue
            seen.add(item.chunk_id)
            if item.chunk_id not in combined:
                combined[item.chunk_id] = [item, 0.0]
            combined[item.chunk_id][1] += 1.0 / (k + rank)
    ordered = sorted(combined.values(), key=lambda pair: (-pair[1], pair[0].chunk_id))[:limit]
    for item, score in ordered:
        item.fusion_score = score
    return [item for item, _ in ordered]


def retrieve_hybrid(question, store, collection, index_path, limit, doc_id_filter=None, chunk_type_filter=None):
    """Run both retrieval paths over the same verified student snapshot."""
    from .retriever import RetrievalResult, retrieve
    metadata = index_metadata(index_path)
    if metadata.get("collection") != collection or not metadata.get("records_sha256"):
        raise ValueError("Lexical index does not identify the requested collection and snapshot")
    dense, timings = retrieve(question, store=store, top_k=limit,
                              doc_id_filter=doc_id_filter, chunk_type_filter=chunk_type_filter)
    if any(item.metadata.get("audience") != "student" or
           item.metadata.get("snapshot_sha256") != metadata["records_sha256"] for item in dense):
        raise ValueError("Qdrant results do not match the student lexical snapshot")
    lexical = [RetrievalResult(payload, vector_score=0.0) for payload in lexical_search(
        question, index_path, collection, limit, doc_id_filter=doc_id_filter, chunk_type_filter=chunk_type_filter)]
    timings["dense_candidates"] = len(dense)
    timings["lexical_candidates"] = len(lexical)
    return reciprocal_rank_fusion([dense, lexical], limit), timings

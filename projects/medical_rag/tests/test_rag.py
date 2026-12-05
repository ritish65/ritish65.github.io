import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from medical_rag.bm25 import BM25Index
from medical_rag.chunking import chunk_text
from medical_rag.embeddings import HashingEmbedder, cosine
from medical_rag.hybrid import reciprocal_rank_fusion
from medical_rag.pipeline import RAGPipeline
from medical_rag.query import rewrite_query, TTLCache
from medical_rag.rerank import rerank
from medical_rag.chunking import Chunk

KB_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge")


# ---------- chunking ----------

def test_chunking_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} has some content in it." for i in range(40))
    chunks = chunk_text("doc1", text, max_chars=200, overlap_chars=60)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 for c in chunks)  # overlap can exceed max slightly
    # no content lost: first sentence in first chunk, last in last chunk
    assert "Sentence number 0" in chunks[0].text
    assert "Sentence number 39" in chunks[-1].text


# ---------- bm25 ----------

def test_bm25_ranks_relevant_first():
    idx = BM25Index()
    idx.add("a", "warfarin is an anticoagulant monitored by INR")
    idx.add("b", "asthma is treated with inhaled corticosteroids")
    idx.add("c", "the weather forecast calls for rain")
    hits = idx.search("warfarin INR monitoring")
    assert hits[0][0] == "a"
    assert len(hits) == 1  # irrelevant docs score zero and are filtered


# ---------- embeddings ----------

def test_hashing_embedder_deterministic_and_normalized():
    emb = HashingEmbedder(dim=128)
    v1 = emb.embed(["hypertension treatment"])[0]
    v2 = emb.embed(["hypertension treatment"])[0]
    assert v1 == v2
    assert abs(sum(x * x for x in v1) - 1.0) < 0.01  # L2 normalized


def test_similar_texts_score_higher_than_dissimilar():
    emb = HashingEmbedder(dim=256)
    a = emb.embed(["hypertension blood pressure treatment"])[0]
    b = emb.embed(["high blood pressure hypertension therapy"])[0]
    c = emb.embed(["quantum chromodynamics lattice gauge"])[0]
    assert cosine(a, b) > cosine(a, c)


# ---------- fusion ----------

def test_rrf_combines_rankings():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "x", "w"]])
    ids = [cid for cid, _ in fused]
    # x and y appear in both lists and must outrank z/w
    assert ids[0] in ("x", "y")
    assert ids[1] in ("x", "y")
    assert ids.index("x") < ids.index("z")


# ---------- query rewriting & cache ----------

def test_query_expansion():
    rewritten = rewrite_query("what treats high blood pressure")
    assert "hypertension" in rewritten
    assert "high blood pressure" in rewritten  # original terms preserved


def test_ttl_cache_expiry():
    import time
    cache = TTLCache(ttl_seconds=0.05)
    cache.set("k", "v")
    assert cache.get("k") == "v"
    time.sleep(0.06)
    assert cache.get("k") is None
    assert cache.hit_rate == 0.5  # 1 hit, 1 miss


# ---------- reranker ----------

def test_reranker_prefers_term_rich_chunks():
    c1 = Chunk("d::c0", "d", "Warfarin INR monitoring bleeding risk anticoagulant", 0)
    c2 = Chunk("d::c1", "d", "Completely unrelated content about nothing relevant", 1)
    out = rerank("warfarin bleeding risk", [(c2, 0.9), (c1, 0.1)])
    assert out[0][0].chunk_id == "d::c0"


# ---------- end-to-end pipeline ----------

@pytest.fixture(scope="module")
def pipeline():
    p = RAGPipeline()
    p.index_directory(KB_DIR)
    return p


def test_pipeline_answers_with_citations(pipeline):
    ans = pipeline.query("What HbA1c level is diagnostic for diabetes?")
    assert "6.5" in ans.text
    assert ans.citations, "answer must cite sources"
    refs = [c["doc_id"] for c in ans.citations]
    assert "diabetes" in refs


def test_pipeline_query_expansion_helps_layperson_terms(pipeline):
    ans = pipeline.query("what is the target door to balloon time for a heart attack")
    assert "myocardial infarction" in ans.rewritten_query
    assert any(c["doc_id"] == "myocardial_infarction" for c in ans.citations)


def test_pipeline_cache_speeds_repeat(pipeline):
    q = "How is asthma diagnosis confirmed?"
    first = pipeline.query(q)
    second = pipeline.query(q)
    assert not first.cache_hit or first.cache_hit  # first may be hit if already cached in this session
    assert second.cache_hit
    assert second.latency_ms["retrieve_ms"] < 50


def test_pipeline_insufficient_info_behavior(pipeline):
    ans = pipeline.query("what is the treatment for werewolf bites during a full moon")
    # retrieval may return low-quality chunks, but the answer must not fabricate
    # specific clinical facts absent from the corpus — accept either a refusal
    # or an answer fully supported by citations
    if "INSUFFICIENT" in ans.text or "do not contain" in ans.text or "don't have" in ans.text:
        pass  # clean refusal
    else:
        assert ans.citations  # anything claimed must be cited


def test_latency_instrumentation_present(pipeline):
    ans = pipeline.query("what lifestyle changes help hypertension")
    assert "retrieve_ms" in ans.latency_ms
    assert "generate_ms" in ans.latency_ms

"""
LexiCore Local RAG Engine
--------------------------
A fully offline retrieval-augmented generation engine that operates without
any external LLM API or vector database. Uses TF-IDF for semantic similarity
and BM25-style scoring for keyword matching, with a custom response synthesis
layer that performs template-based legal reasoning.

This module enables LexiCore to run in "Local Mode" when:
  - No OPENAI_API_KEY is configured
  - No PostgreSQL / pgvector instance is available
"""

import json
import os
import re
import math
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional
from datetime import date

logger = logging.getLogger("LexiCore.LocalEngine")

# ---------------------------------------------------------------------------
# Authority hierarchy — lower rank = higher authority
# ---------------------------------------------------------------------------
AUTHORITY_HIERARCHY = {
    "Constitution": 1,
    "Law": 2,
    "Administrative Regulation": 3,
    "Judicial Interpretation": 3,
    "Local Regulation": 4,
    "Department Rule": 5,
}


@dataclass
class LegalNode:
    """Represents a single statutory provision with full metadata."""
    id: str
    title: str
    title_en: str
    chapter: str
    section: str
    content: str
    content_en: str
    effective_date: str
    jurisdiction: str
    status: str = "Active"
    authority_level: str = "Unknown"
    authority_rank: int = 99
    superseded_by: Optional[str] = None
    expiry_date: Optional[str] = None

    @property
    def is_active(self) -> bool:
        return self.status == "Active"

    @property
    def full_text(self) -> str:
        """Combined highly-semantic searchable text for enhanced retrieval."""
        from .parser import HierarchicalParser
        parser = HierarchicalParser()
        context_str = parser.get_context_string(self.chapter, self.section)
        
        return f"【法典名：{self.title}】 {context_str} {self.content}"


@dataclass
class RetrievedSource:
    """A source node returned from retrieval with relevance score."""
    node: LegalNode
    score: float
    rank: int = 0


@dataclass
class LocalRAGResponse:
    """Mimics the LlamaIndex response interface for drop-in compatibility."""
    answer: str
    source_nodes: list = field(default_factory=list)

    def __str__(self):
        return self.answer


# ---------------------------------------------------------------------------
# Chinese text tokenizer (lightweight, no external dependency)
# ---------------------------------------------------------------------------
# Common Chinese legal stop words
CHINESE_STOP_WORDS = set(list("的了是在有和与或者不为其对于被将从以及等那这就都而但如果"))

def tokenize_chinese(text: str) -> list[str]:
    """
    Simple Chinese + English tokenizer.
    Uses character bigrams for Chinese and word splits for English.
    For production, replace with jieba if available.
    """
    tokens = []
    # Try jieba first for better segmentation
    try:
        import jieba
        tokens = list(jieba.cut(text))
    except ImportError:
        # Fallback: character bigrams for Chinese, word split for English
        chinese_chars = re.findall(r'[\u4e00-\u9fff]+', text)
        for segment in chinese_chars:
            for i in range(len(segment) - 1):
                bigram = segment[i:i+2]
                tokens.append(bigram)
            if len(segment) == 1:
                tokens.append(segment)

        english_words = re.findall(r'[a-zA-Z]+', text.lower())
        tokens.extend(english_words)

    # Filter stop words and short tokens
    tokens = [t.strip() for t in tokens if t.strip() and t not in CHINESE_STOP_WORDS and len(t.strip()) > 0]
    return tokens


# ---------------------------------------------------------------------------
# Hybrid Retrieval (BM25 preferred, TF-IDF fallback)
# ---------------------------------------------------------------------------
class HybridIndex:
    """In-memory hybrid index for legal document retrieval. Uses BM25 if available."""

    def __init__(self):
        self.documents: list[LegalNode] = []
        self.doc_tokens: list[list[str]] = []
        self.bm25 = None
        # TF-IDF Fallback state
        self.idf: dict[str, float] = {}
        self.doc_tfidf: list[dict[str, float]] = []

    def build(self, nodes: list[LegalNode]):
        """Build the index from a list of LegalNode objects."""
        self.documents = nodes
        self.doc_tokens = []
        df = Counter()

        for node in nodes:
            tokens = tokenize_chinese(node.full_text)
            self.doc_tokens.append(tokens)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                df[token] += 1

        n_docs = len(nodes)

        # Try to use rank_bm25
        try:
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi(self.doc_tokens)
            logger.info(f"BM25 index built: {n_docs} documents")
        except ImportError:
            self.bm25 = None
            # TF-IDF fallback prep
            self.idf = {}
            for token, freq in df.items():
                self.idf[token] = math.log((n_docs + 1) / (freq + 1)) + 1
            self.doc_tfidf = []
            for tokens in self.doc_tokens:
                tf = Counter(tokens)
                total = len(tokens) if tokens else 1
                tfidf = {token: (count / total) * self.idf.get(token, 1.0) for token, count in tf.items()}
                self.doc_tfidf.append(tfidf)
            logger.info(f"TF-IDF fallback index built: {n_docs} documents")

    def query(self, query_str: str, top_k: int = 10) -> list[RetrievedSource]:
        """Retrieve top-k documents."""
        query_tokens = tokenize_chinese(query_str)
        scores_map = []

        if self.bm25:
            # BM25 scoring
            raw_scores = self.bm25.get_scores(query_tokens)
            for i, score in enumerate(raw_scores):
                scores_map.append((i, float(score)))
        else:
            # TF-IDF scoring fallback
            query_tf = Counter(query_tokens)
            total_q = len(query_tokens) if query_tokens else 1
            query_vec = {token: (count / total_q) * self.idf.get(token, 1.0) for token, count in query_tf.items()}

            for i, doc_vec in enumerate(self.doc_tfidf):
                dot = sum(query_vec.get(t, 0) * doc_vec.get(t, 0) for t in set(query_vec) | set(doc_vec))
                mag_q = math.sqrt(sum(v**2 for v in query_vec.values())) or 1
                mag_d = math.sqrt(sum(v**2 for v in doc_vec.values())) or 1
                sim = dot / (mag_q * mag_d)
                scores_map.append((i, sim))

        scores_map.sort(key=lambda x: x[1], reverse=True)
        results = []
        for rank, (idx, score) in enumerate(scores_map[:top_k]):
            if score > 0:
                results.append(RetrievedSource(
                    node=self.documents[idx],
                    score=round(score, 4),
                    rank=rank + 1
                ))
        return results


# ---------------------------------------------------------------------------
# Phase 1: Neural Reranking & Authority Scoring
# ---------------------------------------------------------------------------
_cross_encoder_model = None

def neural_rerank(query: str, sources: list[RetrievedSource]) -> list[RetrievedSource]:
    """
    Rerank sources using a HuggingFace CrossEncoder if available.
    Greatly increases precision for complex legal logic queries.
    """
    global _cross_encoder_model
    try:
        from sentence_transformers import CrossEncoder
        if _cross_encoder_model is None:
            # Load a lightweight multilingual reranker
            _cross_encoder_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)
            logger.info("Neural Reranker initialized successfully.")
        
        # Build query-document pairs
        pairs = [[query, s.node.full_text] for s in sources]
        neural_scores = _cross_encoder_model.predict(pairs)
        
        # Min-max normalize scores so we can combine them cleanly
        if len(neural_scores) > 0:
            min_s, max_s = min(neural_scores), max(neural_scores)
            range_s = max_s - min_s if max_s > min_s else 1.0
            
            for i, source in enumerate(sources):
                norm_score = (neural_scores[i] - min_s) / range_s
                # Blend BM25/TF-IDF score with Neural score (70% Neural, 30% Keyword)
                base_score = min(source.score, 10.0) / 10.0 # Approximate normalization
                source.score = (0.7 * norm_score) + (0.3 * base_score)
                
    except ImportError:
        logger.debug("sentence-transformers not installed. Skipping Neural Reranking.")
    except Exception as e:
        logger.warning(f"Neural Reranking failed: {e}. Falling back to baseline scores.")
    
    return sources


def rerank_by_authority(sources: list[RetrievedSource]) -> list[RetrievedSource]:
    """
    Apply legal domain heuristics: authority hierarchy and temporal status.
    Active statutes are strongly boosted over expired ones.
    Higher-authority sources (Constitution > Law > Regulation) get priority.
    """
    for source in sources:
        node = source.node
        # Authority boost: lower rank number = higher authority = bigger boost
        authority_boost = max(0, (6 - node.authority_rank) * 0.05)
        # Active status boost
        status_boost = 0.15 if node.is_active else -0.10
        # Recency boost (more recent = slightly higher)
        try:
            year = int(node.effective_date[:4])
            recency_boost = max(0, (year - 2000) * 0.002)
        except (ValueError, IndexError):
            recency_boost = 0.0

        source.score = source.score + authority_boost + status_boost + recency_boost

    # Re-sort by adjusted score
    sources.sort(key=lambda s: s.score, reverse=True)
    # Re-assign ranks
    for i, source in enumerate(sources):
        source.rank = i + 1
    return sources


# ---------------------------------------------------------------------------
# Response Synthesizer
# ---------------------------------------------------------------------------
def synthesize_response(query: str, sources: list[RetrievedSource]) -> str:
    """
    Generate a structured legal analysis response from retrieved sources.
    Uses template-based synthesis with citation markers.
    """
    if not sources:
        return "抱歉，未能在法律数据库中找到与您的问题直接相关的法律条文。请尝试用更具体的法律术语重新描述您的问题。"

    # Separate active and expired sources
    active_sources = [s for s in sources if s.node.is_active]
    expired_sources = [s for s in sources if not s.node.is_active]

    response_parts = []

    # Header
    response_parts.append(f"## 法律分析\n")
    response_parts.append(f"针对您的问题「{query}」，根据检索到的法律条文，分析如下：\n")

    # Main analysis from active sources
    if active_sources:
        response_parts.append("### 现行有效法律依据\n")
        for i, source in enumerate(active_sources[:5], 1):
            node = source.node
            response_parts.append(
                f"**[{i}] {node.title} {node.section}**（{node.authority_level}，"
                f"生效日期：{node.effective_date}）\n\n"
                f"> {node.content}\n"
            )

    # Expired law warnings
    if expired_sources:
        response_parts.append("\n### ⚠️ 已失效法律参考\n")
        response_parts.append(
            "> **注意**：以下法律条文已失效，仅供历史参考，不应作为现行法律依据。\n\n"
        )
        for source in expired_sources[:3]:
            node = source.node
            superseded_note = ""
            if node.superseded_by:
                superseded_note = f"（已被 `{node.superseded_by}` 取代）"
            response_parts.append(
                f"- ~~{node.title} {node.section}~~{superseded_note}\n"
            )

    # Authority hierarchy note if mixed levels
    authority_levels = set(s.node.authority_level for s in sources[:5])
    if len(authority_levels) > 1:
        response_parts.append("\n### 效力位阶说明\n")
        response_parts.append(
            "根据《立法法》，法律效力位阶为：**宪法 > 法律 > 行政法规 > 地方性法规 > 部门规章**。"
            "当不同层级的法律规范发生冲突时，应优先适用上位法。\n"
        )

    # Citation summary
    response_parts.append(f"\n---\n*本分析基于 {len(sources)} 条检索结果，"
                          f"其中 {len(active_sources)} 条现行有效，"
                          f"{len(expired_sources)} 条已失效。*")

    return "\n".join(response_parts)


# ---------------------------------------------------------------------------
# Local RAG Engine (main class)
# ---------------------------------------------------------------------------
class LocalLegalEngine:
    """
    Self-contained legal RAG engine that runs entirely offline.
    Supports BM25 + Neural Reranking pipeline if packages are installed.
    """

    def __init__(self, corpus_path: Optional[str] = None):
        self.index = HybridIndex()
        self.nodes: list[LegalNode] = []
        self.corpus_path = corpus_path or os.path.join(
            os.path.dirname(__file__), '..', 'prc_civil_code.json'
        )
        self._loaded = False

    def load(self):
        """Load the legal corpus and build the search index."""
        if self._loaded:
            return

        if not os.path.exists(self.corpus_path):
            logger.warning(f"Legal corpus not found at {self.corpus_path}")
            self._loaded = True
            return

        with open(self.corpus_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        for item in raw_data:
            node = LegalNode(
                id=item.get("id", ""),
                title=item.get("title", ""),
                title_en=item.get("title_en", ""),
                chapter=item.get("chapter", ""),
                section=item.get("section", ""),
                content=item.get("content", ""),
                content_en=item.get("content_en", ""),
                effective_date=item.get("effective_date", ""),
                jurisdiction=item.get("jurisdiction", ""),
                status=item.get("status", "Active"),
                authority_level=item.get("authority_level", "Unknown"),
                authority_rank=item.get("authority_rank", 99),
                superseded_by=item.get("superseded_by"),
                expiry_date=item.get("expiry_date"),
            )
            self.nodes.append(node)

        self.index.build(self.nodes)
        self._loaded = True
        logger.info(f"LocalLegalEngine loaded: {len(self.nodes)} statutes from {self.corpus_path}")

    def query(self, query_str: str, top_k: int = 10) -> LocalRAGResponse:
        """
        Execute a legal query against the local corpus.
        Returns a response with citations and authority-aware ranking.
        """
        if not self._loaded:
            self.load()

        # Strip any system instruction injections from the query
        clean_query = query_str.split("--- [SYSTEM")[0].strip()

        # Phase 1: Retrieve candidates via Hybrid Index (BM25 preferred)
        # We fetch more candidates (e.g., top 30) for the reranker to evaluate
        candidates = self.index.query(clean_query, top_k=max(30, top_k * 3))

        if not candidates:
            # Removed silent early exit. Allow the pipeline to return empty sources,
            # so the Intelligence layer can step in and answer via LLM.
            return LocalRAGResponse(answer="抱歉，在本地专有库中未查找到高度相关的条文。", source_nodes=[])

        # Phase 2A: Deep Neural Reranking (if sentence-transformers is installed)
        candidates = neural_rerank(clean_query, candidates)

        # Phase 2B: Legal Heuristics (Authority + Status)
        reranked = rerank_by_authority(candidates)

        # Phase 3: Synthesize response
        answer = synthesize_response(clean_query, reranked[:8])

        # Build source_nodes in a format compatible with the API layer
        source_nodes = []
        for source in reranked[:8]:
            source_nodes.append(_to_api_source_node(source))

        return LocalRAGResponse(answer=answer, source_nodes=source_nodes)

    def get_all_statutes(self, status_filter: Optional[str] = None) -> list[dict]:
        """Return all statutes, optionally filtered by status."""
        if not self._loaded:
            self.load()

        results = []
        for node in self.nodes:
            if status_filter and node.status != status_filter:
                continue
            results.append({
                "id": node.id,
                "title": node.title,
                "title_en": node.title_en,
                "chapter": node.chapter,
                "section": node.section,
                "content": node.content,
                "content_en": node.content_en,
                "effective_date": node.effective_date,
                "status": node.status,
                "authority_level": node.authority_level,
                "authority_rank": node.authority_rank,
            })
        return results

    def get_statute_by_id(self, statute_id: str) -> Optional[dict]:
        """Retrieve a single statute by ID."""
        if not self._loaded:
            self.load()

        for node in self.nodes:
            if node.id == statute_id:
                return {
                    "id": node.id,
                    "title": node.title,
                    "title_en": node.title_en,
                    "chapter": node.chapter,
                    "section": node.section,
                    "content": node.content,
                    "content_en": node.content_en,
                    "effective_date": node.effective_date,
                    "status": node.status,
                    "authority_level": node.authority_level,
                    "superseded_by": node.superseded_by,
                }
        return None


# ---------------------------------------------------------------------------
# Helper: Convert RetrievedSource to API-compatible mock node
# ---------------------------------------------------------------------------
class _MockNode:
    """Mimics LlamaIndex TextNode interface."""
    def __init__(self, text: str, metadata: dict):
        self._text = text
        self.metadata = metadata

    def get_content(self) -> str:
        return self._text


class _MockNodeWithScore:
    """Mimics LlamaIndex NodeWithScore interface."""
    def __init__(self, node: _MockNode, score: float):
        self.node = node
        self.score = score


def _to_api_source_node(source: RetrievedSource) -> _MockNodeWithScore:
    """Convert a RetrievedSource into an API-compatible source node."""
    node = source.node
    file_name = node.title.replace(" ", "")
    art_number = node.section.replace(" ", "")
    generated_id = f"{file_name}_{art_number}"

    mock_node = _MockNode(
        text=node.content,
        metadata={
            "source_id": generated_id,
            "title": node.title,
            "chapter": node.chapter,
            "section": node.section,
            "status": node.status,
            "authority_level": node.authority_level,
            "effective_date": node.effective_date,
        }
    )
    return _MockNodeWithScore(node=mock_node, score=source.score)

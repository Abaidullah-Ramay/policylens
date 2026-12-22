"""Composition root: builds every dependency from :class:`Settings` exactly once.

Tests pass an alternative ``generator`` (or settings pointing at a temp runtime dir); nothing
else in the code base constructs adapters directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from policylens.adapters.embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from policylens.adapters.llm import FixtureGenerator, Generator, build_generator
from policylens.adapters.repository import Repository
from policylens.adapters.vector_store import ChromaVectorStore
from policylens.config import EmbeddingProvider, RerankerKind, Settings
from policylens.ingestion.index import KnowledgeIndex
from policylens.orchestration.graph import PipelineDeps, build_advanced_graph
from policylens.retrieval.rerank import CrossEncoderReranker, LexicalReranker, NoReranker, Reranker
from policylens.retrieval.retrievers import HybridRetriever, VectorOnlyRetriever
from policylens.services.query import QueryService


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider is EmbeddingProvider.SENTENCE_TRANSFORMERS:
        return SentenceTransformerEmbedder(settings.st_embedding_model)
    return HashingEmbedder(settings.hashing_dim)


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker is RerankerKind.CROSS_ENCODER:
        return CrossEncoderReranker(settings.st_cross_encoder_model)
    if settings.reranker is RerankerKind.NONE:
        return NoReranker()
    return LexicalReranker()


@dataclass
class Services:
    settings: Settings
    repo: Repository
    index: KnowledgeIndex
    generator: Generator
    query: QueryService

    def close(self) -> None:
        self.repo.close()


def build_services(settings: Settings, *, generator: Generator | None = None) -> Services:
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    repo = Repository(settings.db_path)
    embedder = build_embedder(settings)
    vectors = ChromaVectorStore(settings.chroma_dir, embedder.model_id)
    index = KnowledgeIndex(repo, embedder, vectors)
    gen = generator or build_generator(settings)
    hybrid = HybridRetriever(
        index,
        candidate_k=settings.candidate_k,
        rrf_k=settings.rrf_k,
        weight_vector=settings.weight_vector,
        weight_lexical=settings.weight_lexical,
    )
    deps = PipelineDeps(
        settings=settings,
        index=index,
        retriever=hybrid,
        reranker=build_reranker(settings),
        generator=gen,
        supports_feedback=not isinstance(gen, FixtureGenerator),
    )
    query = QueryService(
        settings=settings,
        repo=repo,
        index=index,
        generator=gen,
        graph=build_advanced_graph(deps),
        baseline=VectorOnlyRetriever(index),
        reranker_name=deps.reranker.name,
    )
    return Services(settings=settings, repo=repo, index=index, generator=gen, query=query)

"""法律 RAG 的 Elasticsearch 搜索基础设施。"""

from legal_rag.search.bulk_indexer import (
    ElasticsearchBulkIndexError,
    PartitionIndexingInput,
    build_elasticsearch_document,
    iter_partition_documents,
    send_bulk_batch,
)
from legal_rag.search.client import (
    build_elasticsearch_client,
)
from legal_rag.search.config import (
    ElasticsearchSettings,
)
from legal_rag.search.index_admin import (
    ElasticsearchIndexAdminError,
    LegalIndexContract,
    create_index_if_absent,
    load_legal_index_contract,
    validate_live_index_state,
)
from legal_rag.search.index_contract import (
    ElasticsearchIndexContractError,
    EmbeddingArtifactContract,
    build_legal_index_definition,
    load_embedding_artifact_contract,
)
from legal_rag.search.langchain_adapter import (
    LegalHybridLangChainRetriever,
    fused_hit_to_document,
    fused_hits_to_documents,
)
from legal_rag.search.retriever import (
    FusedSearchHit,
    HybridSearchResult,
    LegalHybridRetriever,
    LegalSearchFilters,
    RetrievalSettings,
    SearchHit,
    build_default_hybrid_retriever,
    reciprocal_rank_fusion,
)

__all__ = [
    "ElasticsearchBulkIndexError",
    "ElasticsearchIndexAdminError",
    "ElasticsearchIndexContractError",
    "ElasticsearchSettings",
    "EmbeddingArtifactContract",
    "FusedSearchHit",
    "HybridSearchResult",
    "LegalHybridLangChainRetriever",
    "LegalHybridRetriever",
    "LegalIndexContract",
    "LegalSearchFilters",
    "PartitionIndexingInput",
    "RetrievalSettings",
    "SearchHit",
    "build_default_hybrid_retriever",
    "build_elasticsearch_client",
    "build_elasticsearch_document",
    "build_legal_index_definition",
    "create_index_if_absent",
    "fused_hit_to_document",
    "fused_hits_to_documents",
    "iter_partition_documents",
    "load_embedding_artifact_contract",
    "load_legal_index_contract",
    "reciprocal_rank_fusion",
    "send_bulk_batch",
    "validate_live_index_state",
]

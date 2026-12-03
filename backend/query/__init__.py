"""
Phase 7 Package: Query Understanding & Domain Classification.
"""

from backend.query.catalog import CANONICAL_PRODUCT_KEYS, CANONICAL_PRODUCT_NAMES, KnowledgeCatalog
from backend.query.classifier import DomainAndModuleClassifier, IntentClassifier
from backend.query.models import (
    CatalogEntry,
    IntentType,
    PreprocessedQuery,
    ProductDomain,
    QueryAnalysisResult,
    QueryConfig,
)
from backend.query.preprocessor import preprocess_query
from backend.query.understanding import QueryUnderstandingEngine, analyze_query, get_query_engine

__all__ = [
    "CANONICAL_PRODUCT_KEYS",
    "CANONICAL_PRODUCT_NAMES",
    "CatalogEntry",
    "DomainAndModuleClassifier",
    "IntentClassifier",
    "IntentType",
    "KnowledgeCatalog",
    "PreprocessedQuery",
    "ProductDomain",
    "QueryAnalysisResult",
    "QueryConfig",
    "QueryUnderstandingEngine",
    "analyze_query",
    "get_query_engine",
    "preprocess_query",
]

"""
PostgreSQL and pgvector storage adapters for the UpToSkills RAG pipeline.

Isolates database connection management, pgvector similarity search, recursive
metadata filter compilation, relational metadata persistence, and W1 cache support
behind the existing ingestion and retrieval abstractions.
"""

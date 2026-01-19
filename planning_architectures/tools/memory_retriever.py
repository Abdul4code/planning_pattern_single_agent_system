from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings

from .base_tool import BaseTool, ToolResult


class MemoryType(Enum):
    """Types of memory that can be stored and retrieved."""
    
    COMMONSENSE = "commonsense"  # General knowledge, problem-solving patterns
    DOMAIN_SPECIFIC = "domain_specific"  # Knowledge specific to programming domains
    PAST_EXPERIENCE = "past_experience"  # Solutions from similar past problems
    EXAMPLES = "examples"  # Working code examples
    ANTIPATTERNS = "antipatterns"  # Common mistakes to avoid


class MemoryRetrieverTool(BaseTool):
    """Retrieves similar examples from a ChromaDB persistent store.
    
    Implements the retrieve() step per the paper's specification:
    m = retrieve(E, g; M) where M represents the memory module
    
    Supports multiple memory types:
    - Commonsense knowledge: general problem-solving strategies
    - Domain-specific knowledge: patterns for specific programming domains
    - Past experiences: solutions to similar problems
    - Code examples: working code snippets
    - Antipatterns: mistakes and pitfalls to avoid
    """

    def __init__(
        self,
        *,
        collection_name: str = "planning_memory",
        persist_directory: Optional[str] = None,
        tool_name: str = "memory_retriever",
    ) -> None:
        super().__init__(tool_name)
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
        else:
            self._client = chromadb.EphemeralClient()
        
        # Create separate collections for each memory type
        self._collections: Dict[str, any] = {}
        for memory_type in MemoryType:
            collection_name_typed = f"{collection_name}_{memory_type.value}"
            self._collections[memory_type.value] = self._client.get_or_create_collection(
                name=collection_name_typed
            )

    def add_memory(
        self,
        *,
        memory_type: str,
        doc_id: str,
        text: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """Add a memory entry to the appropriate collection."""
        metadata = metadata or {}
        metadata["memory_type"] = memory_type
        
        if memory_type not in self._collections:
            raise ValueError(f"Unknown memory type: {memory_type}")
        
        self._collections[memory_type].add(
            documents=[text],
            ids=[doc_id],
            metadatas=[metadata],
        )

    def _run(
        self,
        *,
        query: str,
        top_k: int = 3,
        memory_types: Optional[List[str]] = None,
    ) -> ToolResult:
        """Retrieve memories from one or more memory types.
        
        Args:
            query: The query string
            top_k: Number of results per memory type
            memory_types: Specific memory types to query. If None, queries all types.
        
        Returns:
            ToolResult with retrieved memories organized by type
        """
        if memory_types is None:
            memory_types = list(self._collections.keys())
        
        all_results: Dict[str, List[Dict]] = {}
        
        for memory_type in memory_types:
            if memory_type not in self._collections:
                continue
            
            results = self._collections[memory_type].query(
                query_texts=[query],
                n_results=top_k,
            )
            
            documents: List[str] = results.get("documents", [[]])[0]
            metadatas: List[dict] = results.get("metadatas", [[]])[0]
            distances: List[float] = results.get("distances", [[]])[0]
            
            all_results[memory_type] = [
                {
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                }
                for doc, meta, dist in zip(documents, metadatas, distances)
            ]
        
        # Flatten results while preserving memory type information
        flattened_results = []
        for memory_type, entries in all_results.items():
            for entry in entries:
                entry["memory_type"] = memory_type
                flattened_results.append(entry)
        
        # Sort by distance (relevance)
        flattened_results.sort(key=lambda x: x["distance"])
        
        return ToolResult(
            data=flattened_results[:top_k * len(memory_types)],
            metadata={
                "query": query,
                "top_k": top_k,
                "memory_types_queried": memory_types,
                "results_per_type": {k: len(v) for k, v in all_results.items()},
                "total_results": len(flattened_results),
            },
        )


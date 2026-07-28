from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata
from typing import Any, Sequence

import chromadb
import numpy as np

from src.chunker import DocumentChunk
from src.config import (
    COLLECTION_NAME,
    DEFAULT_CONTENT_TYPE,
    DEFAULT_TOP_K,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    VECTOR_BATCH_SIZE,
    VECTOR_STORE_DIR,
)
from src.embedding_service import (
    EmbeddingService,
    get_embedding_service,
)


MetadataValue = str | int | float | bool
Metadata = dict[str, MetadataValue]

COLLECTION_SCHEMA_VERSION = "admin-text-v2"
COSINE_DISTANCE_SPACE = "cosine"


@dataclass(frozen=True)
class VectorSearchResult:
    """
    Represents one TXT theory chunk returned
    by vector search.
    """

    rank: int
    chunk_id: str
    text: str
    distance: float
    relevance_score: float
    metadata: Metadata

    @property
    def source(self) -> str:
        """
        Return the source TXT filename.
        """
        return str(
            self.metadata.get(
                "source",
                "",
            )
        )

    @property
    def source_path(self) -> str:
        """
        Return the relative TXT source path.
        """
        return str(
            self.metadata.get(
                "source_path",
                "",
            )
        )

    @property
    def document_id(self) -> str:
        """
        Return the document identifier.
        """
        return str(
            self.metadata.get(
                "document_id",
                "",
            )
        )

    @property
    def title(self) -> str:
        """
        Return the document title.
        """
        return str(
            self.metadata.get(
                "title",
                "",
            )
        )

    @property
    def topic(self) -> str:
        """
        Return the document topic.
        """
        return str(
            self.metadata.get(
                "topic",
                "",
            )
        )

    @property
    def keywords(self) -> str:
        """
        Return the document keywords.
        """
        return str(
            self.metadata.get(
                "keywords",
                "",
            )
        )

    @property
    def source_description(self) -> str:
        """
        Return the source description.
        """
        return str(
            self.metadata.get(
                "source_description",
                "",
            )
        )

    @property
    def language(self) -> str:
        """
        Return the document language code.
        """
        return str(
            self.metadata.get(
                "language",
                "km",
            )
        )

    @property
    def chunk_index(self) -> int:
        """
        Return the chunk position within the document.
        """
        try:
            return int(
                self.metadata.get(
                    "chunk_index",
                    0,
                )
            )

        except (
            TypeError,
            ValueError,
        ):
            return 0

    @property
    def content_type(self) -> str:
        """
        Return the stored content type.
        """
        return str(
            self.metadata.get(
                "content_type",
                "",
            )
        )


class VectorStoreService:
    """
    Manage the persistent Chroma vector database.

    The collection contains factual Khmer public-
    administration theory chunks created from
    UTF-8 TXT documents.
    """

    def __init__(
        self,
        persist_directory: Path = VECTOR_STORE_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.persist_directory = Path(
            persist_directory
        )

        self.collection_name = (
            collection_name.strip()
        )

        if not self.collection_name:
            raise ValueError(
                "The collection name cannot be empty."
            )

        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else get_embedding_service()
        )

        self.client = chromadb.PersistentClient(
            path=str(
                self.persist_directory
            )
        )

        self._collection: Any | None = None

    # -----------------------------------------------------
    # Text normalization
    # -----------------------------------------------------

    @staticmethod
    def normalize_text(
        text: str,
    ) -> str:
        """
        Normalize Khmer Unicode and unnecessary whitespace
        while preserving paragraph boundaries.
        """
        if not isinstance(
            text,
            str,
        ):
            raise TypeError(
                "Vector-store input must be a string."
            )

        normalized_text = unicodedata.normalize(
            "NFC",
            text,
        )

        normalized_text = normalized_text.replace(
            "\u200b",
            "",
        )

        normalized_text = normalized_text.replace(
            "\ufeff",
            "",
        )

        normalized_text = normalized_text.replace(
            "\u00ad",
            "",
        )

        normalized_text = normalized_text.replace(
            "\r\n",
            "\n",
        )

        normalized_text = normalized_text.replace(
            "\r",
            "\n",
        )

        normalized_text = re.sub(
            r"[ \t]+",
            " ",
            normalized_text,
        )

        normalized_text = re.sub(
            r" *\n *",
            "\n",
            normalized_text,
        )

        normalized_text = re.sub(
            r"\n{3,}",
            "\n\n",
            normalized_text,
        )

        return normalized_text.strip()

    # -----------------------------------------------------
    # Collection management
    # -----------------------------------------------------

    def collection_exists(self) -> bool:
        """
        Check whether the configured collection exists.
        """
        collections = (
            self.client.list_collections()
        )

        for collection in collections:
            collection_name = getattr(
                collection,
                "name",
                collection,
            )

            if (
                str(collection_name)
                == self.collection_name
            ):
                return True

        return False

    @staticmethod
    def _collection_metadata() -> Metadata:
        """
        Return metadata describing the TXT theory
        collection.
        """
        return {
            "description": (
                "KhmerGov Admin Prep AI public "
                "administration theory collection"
            ),
            "embedding_model": (
                EMBEDDING_MODEL_NAME
            ),
            "language": "km",
            "content_type": (
                DEFAULT_CONTENT_TYPE
            ),
            "schema_version": (
                COLLECTION_SCHEMA_VERSION
            ),
        }

    def create_collection(
        self,
        recreate: bool = False,
    ) -> Any:
        """
        Get or create the Chroma collection.

        When recreate is True, the old collection is
        deleted before the new TXT chunks are indexed.
        """
        if (
            recreate
            and self.collection_exists()
        ):
            self.client.delete_collection(
                name=self.collection_name
            )

            self._collection = None

        if self._collection is not None:
            return self._collection

        if self.collection_exists():
            self._collection = (
                self.client.get_collection(
                    name=self.collection_name,
                    embedding_function=None,
                )
            )

            return self._collection

        collection_metadata = (
            self._collection_metadata()
        )

        try:
            self._collection = (
                self.client.create_collection(
                    name=self.collection_name,
                    embedding_function=None,
                    metadata=collection_metadata,
                    configuration={
                        "hnsw": {
                            "space": (
                                COSINE_DISTANCE_SPACE
                            ),
                        },
                    },
                )
            )

        except (
            TypeError,
            ValueError,
        ):
            legacy_metadata = dict(
                collection_metadata
            )

            legacy_metadata[
                "hnsw:space"
            ] = COSINE_DISTANCE_SPACE

            self._collection = (
                self.client.create_collection(
                    name=self.collection_name,
                    embedding_function=None,
                    metadata=legacy_metadata,
                )
            )

        return self._collection

    def get_collection(self) -> Any:
        """
        Return the existing collection.

        Raise an error when TXT ingestion has not
        been completed.
        """
        if self._collection is not None:
            return self._collection

        if not self.collection_exists():
            raise RuntimeError(
                "The vector collection does not exist. "
                "Run python ingest.py first."
            )

        self._collection = (
            self.client.get_collection(
                name=self.collection_name,
                embedding_function=None,
            )
        )

        return self._collection

    # -----------------------------------------------------
    # Metadata
    # -----------------------------------------------------

    @staticmethod
    def chunk_to_metadata(
        chunk: DocumentChunk,
    ) -> Metadata:
        """
        Convert TXT chunk metadata into values
        supported by Chroma.
        """
        return {
            "document_id": (
                chunk.document_id
            ),
            "source": chunk.source,
            "source_path": (
                chunk.source_path
            ),
            "title": chunk.title,
            "topic": chunk.topic,
            "keywords": chunk.keywords,
            "source_description": (
                chunk.source_description
            ),
            "language": chunk.language,
            "chunk_index": int(
                chunk.chunk_index
            ),
            "content_type": (
                chunk.content_type
            ),
            "character_count": int(
                chunk.character_count
            ),
        }

    @staticmethod
    def _validate_chunks(
        chunks: Sequence[DocumentChunk],
    ) -> None:
        """
        Validate TXT chunks before embedding
        and storage.
        """
        if not chunks:
            raise ValueError(
                "No document chunks were provided "
                "for indexing."
            )

        seen_chunk_ids: set[str] = set()

        for chunk in chunks:
            if not chunk.chunk_id.strip():
                raise ValueError(
                    "A document chunk has an empty ID."
                )

            if chunk.chunk_id in seen_chunk_ids:
                raise ValueError(
                    "Duplicate chunk ID detected: "
                    f"{chunk.chunk_id}"
                )

            seen_chunk_ids.add(
                chunk.chunk_id
            )

            if not chunk.document_id.strip():
                raise ValueError(
                    "A document chunk is missing "
                    "its document ID."
                )

            if not chunk.source.strip():
                raise ValueError(
                    "A document chunk is missing "
                    "its source filename."
                )

            if not chunk.source_path.strip():
                raise ValueError(
                    "A document chunk is missing "
                    "its source path."
                )

            if not chunk.text.strip():
                raise ValueError(
                    "A document chunk contains "
                    "empty text."
                )

            if chunk.chunk_index < 1:
                raise ValueError(
                    "Chunk indexes must be "
                    "at least 1."
                )

            if chunk.character_count < 1:
                raise ValueError(
                    "Chunk character counts must be "
                    "at least 1."
                )

            if (
                chunk.character_count
                != len(chunk.text)
            ):
                raise ValueError(
                    "Chunk character count does not "
                    "match its text length."
                )

            if (
                chunk.content_type
                != DEFAULT_CONTENT_TYPE
            ):
                raise ValueError(
                    "Only theory chunks can be indexed. "
                    f"Received content type: "
                    f"{chunk.content_type}"
                )

    # -----------------------------------------------------
    # Indexing
    # -----------------------------------------------------

    def index_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        recreate: bool = True,
        batch_size: int = VECTOR_BATCH_SIZE,
        show_progress: bool = True,
    ) -> int:
        """
        Embed and store all TXT theory chunks.

        The collection is rebuilt by default so removed
        or outdated knowledge cannot remain in Chroma.
        """
        chunk_list = list(
            chunks
        )

        self._validate_chunks(
            chunk_list
        )

        if batch_size < 1:
            raise ValueError(
                "batch_size must be at least 1."
            )

        collection = self.create_collection(
            recreate=recreate
        )

        total_chunks = len(
            chunk_list
        )

        for batch_start in range(
            0,
            total_chunks,
            batch_size,
        ):
            batch_end = min(
                batch_start + batch_size,
                total_chunks,
            )

            batch = chunk_list[
                batch_start:batch_end
            ]

            documents = [
                self.normalize_text(
                    chunk.text
                )
                for chunk in batch
            ]

            if any(
                not document
                for document in documents
            ):
                raise RuntimeError(
                    "One or more normalized chunks "
                    "became empty."
                )

            embedding_batch_size = min(
                EMBEDDING_BATCH_SIZE,
                len(documents),
            )

            embeddings = (
                self.embedding_service
                .embed_passages(
                    passages=documents,
                    batch_size=(
                        embedding_batch_size
                    ),
                    show_progress_bar=False,
                )
            )

            if embeddings.ndim != 2:
                raise RuntimeError(
                    "Passage embeddings must be "
                    "two-dimensional."
                )

            if (
                embeddings.shape[0]
                != len(batch)
            ):
                raise RuntimeError(
                    "The number of generated embeddings "
                    "does not match the number of chunks."
                )

            chunk_ids = [
                chunk.chunk_id
                for chunk in batch
            ]

            metadatas = [
                self.chunk_to_metadata(
                    chunk
                )
                for chunk in batch
            ]

            collection.upsert(
                ids=chunk_ids,
                documents=documents,
                embeddings=(
                    embeddings.tolist()
                ),
                metadatas=metadatas,
            )

            if show_progress:
                print(
                    f"Stored {batch_end}/"
                    f"{total_chunks} chunks"
                )

        stored_count = int(
            collection.count()
        )

        if (
            recreate
            and stored_count
            != total_chunks
        ):
            raise RuntimeError(
                "The stored chunk count does not match "
                "the generated chunk count. "
                f"Expected {total_chunks}, "
                f"stored {stored_count}."
            )

        return stored_count

    # -----------------------------------------------------
    # Vector search
    # -----------------------------------------------------

    def query(
        self,
        query_text: str,
        top_k: int = DEFAULT_TOP_K,
        where: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """
        Search the public-administration theory
        collection using a Khmer query.
        """
        cleaned_query = self.normalize_text(
            query_text
        )

        if not cleaned_query:
            raise ValueError(
                "The search query cannot be empty."
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        collection = self.get_collection()

        collection_count = int(
            collection.count()
        )

        if collection_count == 0:
            raise RuntimeError(
                "The vector collection is empty. "
                "Run ingestion again."
            )

        result_count = min(
            int(top_k),
            collection_count,
        )

        query_embedding = (
            self.embedding_service
            .embed_query(
                cleaned_query
            )
        )

        if query_embedding.ndim != 1:
            raise RuntimeError(
                "The query embedding must be "
                "one-dimensional."
            )

        query_arguments: dict[
            str,
            Any,
        ] = {
            "query_embeddings": [
                query_embedding.tolist()
            ],
            "n_results": result_count,
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if where is not None:
            query_arguments[
                "where"
            ] = where

        raw_results = collection.query(
            **query_arguments
        )

        raw_ids = (
            raw_results.get(
                "ids"
            )
            or []
        )

        raw_documents = (
            raw_results.get(
                "documents"
            )
            or []
        )

        raw_metadatas = (
            raw_results.get(
                "metadatas"
            )
            or []
        )

        raw_distances = (
            raw_results.get(
                "distances"
            )
            or []
        )

        ids = (
            raw_ids[0]
            if raw_ids
            else []
        )

        documents = (
            raw_documents[0]
            if raw_documents
            else []
        )

        metadatas = (
            raw_metadatas[0]
            if raw_metadatas
            else []
        )

        distances = (
            raw_distances[0]
            if raw_distances
            else []
        )

        if not ids:
            return []

        search_results: list[
            VectorSearchResult
        ] = []

        for index, chunk_id in enumerate(
            ids
        ):
            document = ""

            if (
                index < len(documents)
                and documents[index] is not None
            ):
                document = str(
                    documents[index]
                )

            metadata: Metadata = {}

            if (
                index < len(metadatas)
                and metadatas[index] is not None
            ):
                metadata = dict(
                    metadatas[index]
                )

            distance = 1.0

            if (
                index < len(distances)
                and distances[index] is not None
            ):
                try:
                    distance = float(
                        distances[index]
                    )

                except (
                    TypeError,
                    ValueError,
                ):
                    distance = 1.0

            relevance_score = float(
                np.clip(
                    1.0 - distance,
                    -1.0,
                    1.0,
                )
            )

            search_results.append(
                VectorSearchResult(
                    rank=index + 1,
                    chunk_id=str(
                        chunk_id
                    ),
                    text=document,
                    distance=distance,
                    relevance_score=(
                        relevance_score
                    ),
                    metadata=metadata,
                )
            )

        return search_results

    # -----------------------------------------------------
    # Utility methods
    # -----------------------------------------------------

    def count(self) -> int:
        """
        Return the number of stored TXT chunks.
        """
        return int(
            self.get_collection().count()
        )

    def warm_up(self) -> None:
        """
        Initialize Chroma and the embedding model before
        the first visible user question.
        """
        try:
            if self.count() < 1:
                return

            self.query(
                query_text=(
                    "តើរដ្ឋបាលសាធារណៈ"
                    "មានន័យដូចម្តេច?"
                ),
                top_k=1,
                where={
                    "content_type": (
                        DEFAULT_CONTENT_TYPE
                    ),
                },
            )

        except Exception as error:
            print(
                "Vector-store warm-up failed: "
                f"{error}"
            )

    def delete_collection(self) -> None:
        """
        Delete the configured Chroma collection.
        """
        if self.collection_exists():
            self.client.delete_collection(
                name=self.collection_name
            )

        self._collection = None
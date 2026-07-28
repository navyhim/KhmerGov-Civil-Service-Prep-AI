from __future__ import annotations

from functools import lru_cache
import re
from typing import Sequence
import unicodedata

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
)


QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

KNOWN_PREFIX_PATTERN = re.compile(
    r"^(?:query|passage)\s*:\s*",
    flags=re.IGNORECASE,
)


class EmbeddingService:
    """
    Generate normalized multilingual E5 embeddings for
    Khmer questions and TXT knowledge-document passages.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        if not isinstance(
            model_name,
            str,
        ):
            raise TypeError(
                "The embedding model name must be a string."
            )

        cleaned_model_name = (
            model_name.strip()
        )

        if not cleaned_model_name:
            raise ValueError(
                "The embedding model name cannot be empty."
            )

        self.model_name = cleaned_model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """
        Load the embedding model once when it is first used.
        """
        if self._model is None:
            self._model = SentenceTransformer(
                self.model_name
            )

        return self._model

    @staticmethod
    def normalize_text(
        text: str,
    ) -> str:
        """
        Normalize Khmer Unicode and unnecessary whitespace.
        """
        if not isinstance(
            text,
            str,
        ):
            raise TypeError(
                "Embedding input must be a string."
            )

        normalized_text = (
            unicodedata.normalize(
                "NFC",
                text,
            )
        )

        normalized_text = (
            normalized_text.replace(
                "\u200b",
                "",
            )
        )

        normalized_text = (
            normalized_text.replace(
                "\ufeff",
                "",
            )
        )

        normalized_text = (
            normalized_text.replace(
                "\u00ad",
                "",
            )
        )

        normalized_text = (
            normalized_text.replace(
                "\r\n",
                "\n",
            )
        )

        normalized_text = (
            normalized_text.replace(
                "\r",
                "\n",
            )
        )

        normalized_text = re.sub(
            r"\s+",
            " ",
            normalized_text,
        )

        return normalized_text.strip()

    @classmethod
    def remove_existing_prefix(
        cls,
        text: str,
    ) -> str:
        """
        Remove an existing E5 query or passage prefix.

        This prevents accidental values such as:
        query: passage: text
        """
        cleaned_text = cls.normalize_text(
            text
        )

        return KNOWN_PREFIX_PATTERN.sub(
            "",
            cleaned_text,
            count=1,
        ).strip()

    @classmethod
    def prepare_query(
        cls,
        text: str,
    ) -> str:
        """
        Prepare one user question using the E5 query prefix.
        """
        cleaned_text = cls.remove_existing_prefix(
            text
        )

        if not cleaned_text:
            raise ValueError(
                "The query text cannot be empty."
            )

        return (
            QUERY_PREFIX
            + cleaned_text
        )

    @classmethod
    def prepare_passage(
        cls,
        text: str,
    ) -> str:
        """
        Prepare one TXT document passage using the
        E5 passage prefix.
        """
        cleaned_text = cls.remove_existing_prefix(
            text
        )

        if not cleaned_text:
            raise ValueError(
                "The passage text cannot be empty."
            )

        return (
            PASSAGE_PREFIX
            + cleaned_text
        )

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:
        """
        Convert one user question into one normalized vector.
        """
        prepared_query = self.prepare_query(
            query
        )

        embeddings = self.model.encode(
            [prepared_query],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        embedding_array = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embedding_array.ndim != 2:
            raise RuntimeError(
                "Query embeddings must be returned as "
                "a two-dimensional array."
            )

        if embedding_array.shape[0] != 1:
            raise RuntimeError(
                "Exactly one query embedding was expected."
            )

        vector = embedding_array[0]

        if vector.ndim != 1:
            raise RuntimeError(
                "The query embedding must be "
                "one-dimensional."
            )

        if vector.size == 0:
            raise RuntimeError(
                "The query embedding is empty."
            )

        if not np.isfinite(
            vector
        ).all():
            raise RuntimeError(
                "The query embedding contains invalid values."
            )

        return vector

    def embed_passages(
        self,
        passages: Sequence[str],
        batch_size: int = EMBEDDING_BATCH_SIZE,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Convert TXT document passages into normalized vectors.
        """
        try:
            validated_batch_size = int(
                batch_size
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                "batch_size must be an integer."
            ) from error

        if validated_batch_size < 1:
            raise ValueError(
                "batch_size must be at least 1."
            )

        passage_list = list(
            passages
        )

        if not passage_list:
            return np.empty(
                shape=(
                    0,
                    self.embedding_dimension,
                ),
                dtype=np.float32,
            )

        prepared_passages = [
            self.prepare_passage(
                passage
            )
            for passage in passage_list
        ]

        embeddings = self.model.encode(
            prepared_passages,
            batch_size=validated_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=(
                show_progress_bar
            ),
        )

        embedding_array = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embedding_array.ndim != 2:
            raise RuntimeError(
                "Passage embeddings must be "
                "a two-dimensional array."
            )

        if (
            embedding_array.shape[0]
            != len(prepared_passages)
        ):
            raise RuntimeError(
                "The number of passage embeddings does not "
                "match the number of input passages."
            )

        if embedding_array.shape[1] < 1:
            raise RuntimeError(
                "Passage embeddings have no dimensions."
            )

        if not np.isfinite(
            embedding_array
        ).all():
            raise RuntimeError(
                "One or more passage embeddings contain "
                "invalid values."
            )

        return embedding_array

    def warm_up(self) -> None:
        """
        Load the model and run one Khmer public-
        administration query.
        """
        self.embed_query(
            "តើរដ្ឋបាលសាធារណៈមានន័យដូចម្តេច?"
        )

    @property
    def embedding_dimension(self) -> int:
        """
        Return the number of values in one embedding vector.
        """
        if hasattr(
            self.model,
            "get_embedding_dimension",
        ):
            dimension = (
                self.model
                .get_embedding_dimension()
            )

        else:
            dimension = (
                self.model
                .get_sentence_embedding_dimension()
            )

        if dimension is None:
            raise RuntimeError(
                "The embedding dimension could not "
                "be determined."
            )

        validated_dimension = int(
            dimension
        )

        if validated_dimension < 1:
            raise RuntimeError(
                "The embedding dimension must be "
                "greater than zero."
            )

        return validated_dimension

    @staticmethod
    def cosine_similarity(
        first_vector: np.ndarray,
        second_vector: np.ndarray,
    ) -> float:
        """
        Calculate cosine similarity between two vectors.
        """
        first = np.asarray(
            first_vector,
            dtype=np.float32,
        )

        second = np.asarray(
            second_vector,
            dtype=np.float32,
        )

        if first.ndim != 1:
            raise ValueError(
                "The first vector must be "
                "one-dimensional."
            )

        if second.ndim != 1:
            raise ValueError(
                "The second vector must be "
                "one-dimensional."
            )

        if first.shape != second.shape:
            raise ValueError(
                "Both vectors must have the same dimension."
            )

        if first.size == 0:
            raise ValueError(
                "Embedding vectors cannot be empty."
            )

        if not np.isfinite(
            first
        ).all():
            raise ValueError(
                "The first vector contains invalid values."
            )

        if not np.isfinite(
            second
        ).all():
            raise ValueError(
                "The second vector contains invalid values."
            )

        first_norm = float(
            np.linalg.norm(
                first
            )
        )

        second_norm = float(
            np.linalg.norm(
                second
            )
        )

        if (
            first_norm == 0.0
            or second_norm == 0.0
        ):
            return 0.0

        similarity = float(
            np.dot(
                first,
                second,
            )
            / (
                first_norm
                * second_norm
            )
        )

        return float(
            np.clip(
                similarity,
                -1.0,
                1.0,
            )
        )


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """
    Return one shared embedding-service instance.
    """
    return EmbeddingService()
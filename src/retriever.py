from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log
import re
from typing import Any, Sequence
import unicodedata

from src.config import (
    DEFAULT_CONTENT_TYPE,
    DEFAULT_TOP_K,
    MAX_CONTEXT_CHARACTERS,
    MIN_RELEVANCE_SCORE,
    MIN_RETRIEVAL_CHARACTERS,
    RETRIEVAL_CANDIDATE_MULTIPLIER,
)
from src.vector_store import (
    VectorSearchResult,
    VectorStoreService,
)


NO_INFORMATION_MESSAGE = (
    "រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់"
    "នៅក្នុងឯកសារដែលបានដាក់បញ្ចូលទេ។"
)


# ---------------------------------------------------------
# Hybrid retrieval settings
# ---------------------------------------------------------

MAX_QUERY_VARIANTS = 5

LEXICAL_RESULT_LIMIT = 40
CHARACTER_NGRAM_SIZE = 3

BM25_K1 = 1.5
BM25_B = 0.75

RRF_K = 60

DENSE_SCORE_WEIGHT = 0.52
DENSE_RANK_WEIGHT = 0.16
LEXICAL_RANK_WEIGHT = 0.10
LEXICAL_SCORE_WEIGHT = 0.08
LEXICAL_COVERAGE_WEIGHT = 0.07
METADATA_MATCH_WEIGHT = 0.07

LEXICAL_COVERAGE_THRESHOLD = 0.45
LEXICAL_ONLY_COVERAGE_THRESHOLD = 0.65

MAX_CHUNKS_PER_DOCUMENT = 3


# ---------------------------------------------------------
# Stored TXT metadata headers
# ---------------------------------------------------------

HEADER_PREFIXES = (
    "ចំណងជើង៖",
    "ចំណងជើង:",
    "ប្រធានបទ៖",
    "ប្រធានបទ:",
    "ពាក្យគន្លឹះ៖",
    "ពាក្យគន្លឹះ:",
    "ប្រភពមូលដ្ឋាន៖",
    "ប្រភពមូលដ្ឋាន:",
)


# ---------------------------------------------------------
# Question intent terms
# ---------------------------------------------------------

DEFINITION_QUERY_TERMS = (
    "មានន័យដូចម្តេច",
    "មានន័យយ៉ាងដូចម្តេច",
    "មានន័យអ្វី",
    "ជាអ្វី",
    "និយមន័យ",
)

DEFINITION_EVIDENCE_TERMS = (
    "គឺជា",
    "សំដៅលើ",
    "មានន័យថា",
    "និយមន័យ",
)

EXPLANATION_QUERY_TERMS = (
    "ពន្យល់",
    "បកស្រាយ",
    "រៀបរាប់",
    "សេចក្តីពន្យល់",
)

COUNT_QUERY_TERMS = (
    "ប៉ុន្មាន",
    "ចំនួន",
)

LIST_QUERY_TERMS = (
    "អ្វីខ្លះ",
    "រាយ",
    "បញ្ជី",
)

ROLE_QUERY_TERMS = (
    "តួនាទី",
    "មុខងារ",
    "ភារកិច្ច",
    "កាតព្វកិច្ច",
    "ទំនួលខុសត្រូវ",
)

ROLE_EVIDENCE_TERMS = (
    "តួនាទី",
    "មុខងារ",
    "ភារកិច្ច",
    "កាតព្វកិច្ច",
    "ទទួលខុសត្រូវ",
)

IMPORTANCE_QUERY_TERMS = (
    "សារៈសំខាន់",
    "ហេតុអ្វី",
    "ប្រយោជន៍",
)

IMPORTANCE_EVIDENCE_TERMS = (
    "សារៈសំខាន់",
    "ជួយ",
    "ដើម្បី",
    "ធានា",
    "លើកកម្ពស់",
    "ពង្រឹង",
)

PROCESS_QUERY_TERMS = (
    "ជំហាន",
    "ដំណាក់កាល",
    "នីតិវិធី",
    "ដំណើរការ",
    "យ៉ាងដូចម្តេច",
)

PROCESS_EVIDENCE_TERMS = (
    "ជំហាន",
    "ដំណាក់កាល",
    "នីតិវិធី",
    "ដំណើរការ",
    "ទី១",
    "ទី២",
)

COMPARISON_QUERY_TERMS = (
    "ខុសគ្នា",
    "ប្រៀបធៀប",
    "ភាពខុសគ្នា",
)

DATE_QUERY_TERMS = (
    "ថ្ងៃខែឆ្នាំ",
    "ថ្ងៃណា",
    "ខែណា",
    "ឆ្នាំណា",
    "កាលបរិច្ឆេទ",
)

QUESTION_FILLER_PHRASES = (
    "មានន័យយ៉ាងដូចម្តេច",
    "មានន័យដូចម្តេច",
    "មានន័យអ្វី",
    "សេចក្តីពន្យល់",
    "ចូរពន្យល់",
    "សូមពន្យល់",
    "ពន្យល់យ៉ាងខ្លីអំពី",
    "ពន្យល់អំពី",
    "បកស្រាយអំពី",
    "រៀបរាប់អំពី",
    "តើមានអ្វីខ្លះ",
    "មានអ្វីខ្លះ",
    "តើមានប៉ុន្មាន",
    "មានប៉ុន្មាន",
    "មានតួនាទីអ្វី",
    "មានមុខងារអ្វី",
    "មានភារកិច្ចអ្វី",
    "មានកាតព្វកិច្ចអ្វី",
    "មានសារៈសំខាន់អ្វី",
    "ហេតុអ្វី",
    "យ៉ាងដូចម្តេច",
    "និយមន័យ",
    "ជាអ្វី",
    "តើ",
    "ចូរ",
    "សូម",
    "ពន្យល់",
    "បកស្រាយ",
    "រៀបរាប់",
    "អំពី",
    "?",
    "។",
)

YEAR_PATTERN = re.compile(
    r"(?<![០-៩0-9])[០-៩0-9]{4}"
    r"(?![០-៩0-9])"
)

NUMBER_PATTERN = re.compile(
    r"(?<![០-៩0-9])[០-៩0-9]+"
    r"(?![០-៩0-9])"
)


@dataclass(frozen=True)
class RetrievalResponse:
    """
    Represents the final result of hybrid retrieval.
    """

    query: str
    results: list[VectorSearchResult]
    context: str
    has_sufficient_evidence: bool
    message: str

    @property
    def best_score(self) -> float:
        """
        Return the strongest final retrieval score.
        """
        if not self.results:
            return 0.0

        return float(
            self.results[0].metadata.get(
                "hybrid_score",
                self.results[0].relevance_score,
            )
        )


class RetrieverService:
    """
    Retrieve grounded public-administration evidence.

    The retriever combines:
    - multilingual E5 semantic search;
    - Khmer character-based BM25;
    - document metadata matching;
    - controlled query expansion;
    - reciprocal-rank fusion;
    - duplicate removal;
    - document diversity.
    """

    def __init__(
        self,
        vector_store: VectorStoreService | Any | None = None,
        minimum_relevance_score: float = MIN_RELEVANCE_SCORE,
        minimum_characters: int = MIN_RETRIEVAL_CHARACTERS,
        candidate_multiplier: int = (
            RETRIEVAL_CANDIDATE_MULTIPLIER
        ),
        maximum_context_characters: int = (
            MAX_CONTEXT_CHARACTERS
        ),
    ) -> None:
        self.vector_store = (
            vector_store
            if vector_store is not None
            else VectorStoreService()
        )

        self.minimum_relevance_score = float(
            minimum_relevance_score
        )

        self.minimum_characters = int(
            minimum_characters
        )

        self.candidate_multiplier = int(
            candidate_multiplier
        )

        self.maximum_context_characters = int(
            maximum_context_characters
        )

        self._validate_settings()

    def _validate_settings(self) -> None:
        """
        Validate retrieval settings.
        """
        if not (
            0.0
            <= self.minimum_relevance_score
            <= 1.0
        ):
            raise ValueError(
                "minimum_relevance_score must be "
                "between 0 and 1."
            )

        if self.minimum_characters < 1:
            raise ValueError(
                "minimum_characters must be at least 1."
            )

        if self.candidate_multiplier < 1:
            raise ValueError(
                "candidate_multiplier must be at least 1."
            )

        if self.maximum_context_characters < 100:
            raise ValueError(
                "maximum_context_characters must be "
                "at least 100."
            )

    # -----------------------------------------------------
    # Text normalization
    # -----------------------------------------------------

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
                "Retrieval input must be a string."
            )

        normalized = unicodedata.normalize(
            "NFC",
            text,
        )

        for character in (
            "\u200b",
            "\ufeff",
            "\u00ad",
        ):
            normalized = normalized.replace(
                character,
                "",
            )

        normalized = normalized.replace(
            "\r\n",
            "\n",
        )

        normalized = normalized.replace(
            "\r",
            "\n",
        )

        normalized = re.sub(
            r"\s+",
            " ",
            normalized,
        )

        return normalized.strip()

    @classmethod
    def normalize_for_comparison(
        cls,
        text: str,
    ) -> str:
        """
        Normalize text for lexical and substring matching.
        """
        normalized = cls.normalize_text(
            text
        ).casefold()

        normalized = re.sub(
            r"\s+",
            "",
            normalized,
        )

        normalized = re.sub(
            r"[.,!?។៖;:()\[\]{}\"'«»\-_/|៕]",
            "",
            normalized,
        )

        return normalized

    @staticmethod
    def _normalize_document_text(
        text: str,
    ) -> str:
        """
        Normalize document text while preserving
        paragraph and line boundaries.
        """
        if not isinstance(
            text,
            str,
        ):
            return ""

        normalized = unicodedata.normalize(
            "NFC",
            text,
        )

        for character in (
            "\u200b",
            "\ufeff",
            "\u00ad",
        ):
            normalized = normalized.replace(
                character,
                "",
            )

        normalized = normalized.replace(
            "\r\n",
            "\n",
        )

        normalized = normalized.replace(
            "\r",
            "\n",
        )

        normalized = re.sub(
            r"[ \t]+",
            " ",
            normalized,
        )

        normalized = re.sub(
            r" *\n *",
            "\n",
            normalized,
        )

        normalized = re.sub(
            r"\n{3,}",
            "\n\n",
            normalized,
        )

        return normalized.strip()

    @classmethod
    def extract_body_text(
        cls,
        text: str,
    ) -> str:
        """
        Remove repeated TXT metadata headers from a chunk.

        Metadata remains useful for retrieval, but only the
        factual body is passed to the language model.
        """
        normalized = cls._normalize_document_text(
            text
        )

        if not normalized:
            return ""

        lines = normalized.splitlines()
        body_start = 0

        while body_start < len(
            lines
        ):
            line = lines[
                body_start
            ].strip()

            if not line:
                body_start += 1
                continue

            if any(
                line.startswith(
                    prefix
                )
                for prefix in HEADER_PREFIXES
            ):
                body_start += 1
                continue

            break

        body_text = "\n".join(
            lines[
                body_start:
            ]
        ).strip()

        return (
            body_text
            or normalized
        )

    @classmethod
    def _contains_any_term(
        cls,
        text: str,
        terms: Sequence[str],
    ) -> bool:
        """
        Check whether normalized text contains any term.
        """
        normalized_text = (
            cls.normalize_for_comparison(
                text
            )
        )

        return any(
            cls.normalize_for_comparison(
                term
            )
            in normalized_text
            for term in terms
        )

    # -----------------------------------------------------
    # Query understanding and expansion
    # -----------------------------------------------------

    @classmethod
    def _extract_query_subject(
        cls,
        query: str,
    ) -> str:
        """
        Extract the main subject from a Khmer question.
        """
        subject = cls.normalize_text(
            query
        )

        for phrase in sorted(
            QUESTION_FILLER_PHRASES,
            key=len,
            reverse=True,
        ):
            subject = subject.replace(
                phrase,
                " ",
            )

        subject = re.sub(
            r"\s+",
            " ",
            subject,
        )

        return subject.strip(
            " ៖:?!។,;-"
        )

    @classmethod
    def _build_query_variants(
        cls,
        query: str,
    ) -> list[str]:
        """
        Create controlled public-administration
        query variants.
        """
        original_query = cls.normalize_text(
            query
        )

        variants: list[str] = [
            original_query
        ]

        def add_variant(
            variant: str,
        ) -> None:
            cleaned_variant = cls.normalize_text(
                variant
            )

            if (
                cleaned_variant
                and cleaned_variant not in variants
                and len(variants) < MAX_QUERY_VARIANTS
            ):
                variants.append(
                    cleaned_variant
                )

        subject = cls._extract_query_subject(
            original_query
        )

        normalized_subject = (
            cls.normalize_for_comparison(
                subject
            )
        )

        if len(
            normalized_subject
        ) >= 3:
            add_variant(
                subject
            )

        if cls._contains_any_term(
            original_query,
            DEFINITION_QUERY_TERMS,
        ):
            add_variant(
                f"និយមន័យ {subject}"
            )

            add_variant(
                f"{subject} គឺជា"
            )

        elif cls._contains_any_term(
            original_query,
            ROLE_QUERY_TERMS,
        ):
            add_variant(
                f"តួនាទី មុខងារ ភារកិច្ច "
                f"{subject}"
            )

        elif cls._contains_any_term(
            original_query,
            IMPORTANCE_QUERY_TERMS,
        ):
            add_variant(
                f"សារៈសំខាន់ និងគោលបំណង "
                f"{subject}"
            )

        elif cls._contains_any_term(
            original_query,
            PROCESS_QUERY_TERMS,
        ):
            add_variant(
                f"ដំណាក់កាល ជំហាន នីតិវិធី "
                f"{subject}"
            )

        elif cls._contains_any_term(
            original_query,
            COMPARISON_QUERY_TERMS,
        ):
            add_variant(
                f"ភាពខុសគ្នា និងការប្រៀបធៀប "
                f"{subject}"
            )

        if (
            cls._contains_any_term(
                original_query,
                COUNT_QUERY_TERMS,
            )
            or cls._contains_any_term(
                original_query,
                LIST_QUERY_TERMS,
            )
        ):
            add_variant(
                f"{subject} ចំនួនសរុប "
                "និងធាតុសំខាន់ៗ"
            )

        return variants

    # -----------------------------------------------------
    # Chroma filtering
    # -----------------------------------------------------

    @staticmethod
    def _combine_where_filter(
        where: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """
        Ensure that only theory chunks are searched.
        """
        theory_filter: dict[str, Any] = {
            "content_type": (
                DEFAULT_CONTENT_TYPE
            ),
        }

        if (
            where is None
            or where == theory_filter
        ):
            return theory_filter

        return {
            "$and": [
                where,
                theory_filter,
            ]
        }

    # -----------------------------------------------------
    # Dense semantic retrieval
    # -----------------------------------------------------

    def _retrieve_dense_candidates(
        self,
        query_variants: Sequence[str],
        top_k: int,
        where: dict[str, Any],
    ) -> list[VectorSearchResult]:
        """
        Run vector search for every query variant.
        """
        merged: dict[
            str,
            VectorSearchResult,
        ] = {}

        for query_variant in query_variants:
            try:
                results = self.vector_store.query(
                    query_text=query_variant,
                    top_k=top_k,
                    where=where,
                )

            except Exception as error:
                print(
                    "Dense retrieval failed for "
                    f"'{query_variant}': {error}"
                )

                continue

            for rank, result in enumerate(
                results,
                start=1,
            ):
                existing = merged.get(
                    result.chunk_id
                )

                previous_rrf = (
                    float(
                        existing.metadata.get(
                            "dense_rrf",
                            0.0,
                        )
                    )
                    if existing is not None
                    else 0.0
                )

                dense_rrf = (
                    previous_rrf
                    + 1.0
                    / (
                        RRF_K
                        + rank
                    )
                )

                previous_dense_score = (
                    float(
                        existing.metadata.get(
                            "dense_score",
                            existing.relevance_score,
                        )
                    )
                    if existing is not None
                    else 0.0
                )

                dense_score = max(
                    previous_dense_score,
                    float(
                        result.relevance_score
                    ),
                )

                base_result = result

                if (
                    existing is not None
                    and existing.relevance_score
                    > result.relevance_score
                ):
                    base_result = existing

                metadata = dict(
                    base_result.metadata
                )

                metadata[
                    "dense_score"
                ] = round(
                    dense_score,
                    6,
                )

                metadata[
                    "dense_rrf"
                ] = dense_rrf

                metadata[
                    "dense_query"
                ] = query_variant

                merged[
                    result.chunk_id
                ] = VectorSearchResult(
                    rank=base_result.rank,
                    chunk_id=(
                        base_result.chunk_id
                    ),
                    text=base_result.text,
                    distance=(
                        base_result.distance
                    ),
                    relevance_score=(
                        dense_score
                    ),
                    metadata=metadata,
                )

        return list(
            merged.values()
        )

    # -----------------------------------------------------
    # Khmer character BM25
    # -----------------------------------------------------

    @classmethod
    def _character_tokens(
        cls,
        text: str,
    ) -> list[str]:
        """
        Create Khmer character n-gram tokens.

        Character n-grams improve matching for Khmer
        spacing differences and spelling variations.
        """
        normalized = (
            cls.normalize_for_comparison(
                text
            )
        )

        if not normalized:
            return []

        if (
            len(normalized)
            < CHARACTER_NGRAM_SIZE
        ):
            return [
                normalized
            ]

        return [
            normalized[
                index:
                index
                + CHARACTER_NGRAM_SIZE
            ]
            for index in range(
                len(normalized)
                - CHARACTER_NGRAM_SIZE
                + 1
            )
        ]

    @staticmethod
    def _bm25_score(
        query_tokens: Sequence[str],
        document_term_frequency: Counter[str],
        document_length: int,
        average_document_length: float,
        document_frequency: Counter[str],
        document_count: int,
    ) -> float:
        """
        Calculate a BM25 score for one chunk.
        """
        if (
            not query_tokens
            or document_length < 1
            or document_count < 1
        ):
            return 0.0

        score = 0.0

        for token in set(
            query_tokens
        ):
            term_frequency = (
                document_term_frequency.get(
                    token,
                    0,
                )
            )

            if term_frequency <= 0:
                continue

            matching_documents = (
                document_frequency.get(
                    token,
                    0,
                )
            )

            inverse_document_frequency = log(
                1.0
                + (
                    document_count
                    - matching_documents
                    + 0.5
                )
                / (
                    matching_documents
                    + 0.5
                )
            )

            denominator = (
                term_frequency
                + BM25_K1
                * (
                    1.0
                    - BM25_B
                    + BM25_B
                    * document_length
                    / max(
                        average_document_length,
                        1.0,
                    )
                )
            )

            score += (
                inverse_document_frequency
                * term_frequency
                * (
                    BM25_K1
                    + 1.0
                )
                / denominator
            )

        return score

    @staticmethod
    def _query_coverage(
        query_tokens: Sequence[str],
        document_tokens: Sequence[str],
    ) -> float:
        """
        Measure how much of the query occurs in a chunk.
        """
        query_token_set = set(
            query_tokens
        )

        document_token_set = set(
            document_tokens
        )

        if not query_token_set:
            return 0.0

        return (
            len(
                query_token_set.intersection(
                    document_token_set
                )
            )
            / len(
                query_token_set
            )
        )

    @staticmethod
    def _metadata_text(
        metadata: dict[str, Any],
    ) -> str:
        """
        Join retrieval-oriented document metadata.
        """
        metadata_parts: list[str] = []

        for field_name in (
            "title",
            "topic",
            "keywords",
        ):
            value = str(
                metadata.get(
                    field_name,
                    "",
                )
            ).strip()

            if value:
                metadata_parts.append(
                    value
                )

        return " ".join(
            metadata_parts
        )

    def _retrieve_lexical_candidates(
        self,
        query_variants: Sequence[str],
        where: dict[str, Any],
    ) -> list[VectorSearchResult]:
        """
        Retrieve chunks using character-based BM25.
        """
        try:
            collection = (
                self.vector_store
                .get_collection()
            )

            raw_results = collection.get(
                where=where,
                include=[
                    "documents",
                    "metadatas",
                ],
            )

        except Exception as error:
            print(
                "Lexical retrieval failed: "
                f"{error}"
            )

            return []

        chunk_ids = (
            raw_results.get(
                "ids"
            )
            or []
        )

        documents = (
            raw_results.get(
                "documents"
            )
            or []
        )

        metadatas = (
            raw_results.get(
                "metadatas"
            )
            or []
        )

        records: list[
            tuple[
                str,
                str,
                dict[str, Any],
                str,
            ]
        ] = []

        for index, chunk_id in enumerate(
            chunk_ids
        ):
            if index >= len(
                documents
            ):
                continue

            raw_document = documents[
                index
            ]

            if raw_document is None:
                continue

            document_text = str(
                raw_document
            ).strip()

            if not document_text:
                continue

            metadata: dict[
                str,
                Any,
            ] = {}

            if (
                index < len(
                    metadatas
                )
                and metadatas[
                    index
                ] is not None
            ):
                metadata = dict(
                    metadatas[
                        index
                    ]
                )

            body_text = (
                self.extract_body_text(
                    document_text
                )
            )

            metadata_text = (
                self._metadata_text(
                    metadata
                )
            )

            searchable_text = " ".join(
                part
                for part in (
                    metadata_text,
                    body_text,
                )
                if part
            )

            records.append(
                (
                    str(
                        chunk_id
                    ),
                    document_text,
                    metadata,
                    searchable_text,
                )
            )

        if not records:
            return []

        document_tokens = [
            self._character_tokens(
                searchable_text
            )
            for (
                _,
                _,
                _,
                searchable_text,
            ) in records
        ]

        document_term_frequencies = [
            Counter(
                tokens
            )
            for tokens in document_tokens
        ]

        document_lengths = [
            len(
                tokens
            )
            for tokens in document_tokens
        ]

        average_document_length = (
            sum(
                document_lengths
            )
            / len(
                document_lengths
            )
            if document_lengths
            else 1.0
        )

        document_frequency: Counter[
            str
        ] = Counter()

        for tokens in document_tokens:
            document_frequency.update(
                set(
                    tokens
                )
            )

        candidate_data: dict[
            str,
            dict[str, Any],
        ] = {}

        for query_variant in query_variants:
            query_tokens = (
                self._character_tokens(
                    query_variant
                )
            )

            ranked_results: list[
                tuple[
                    float,
                    float,
                    int,
                ]
            ] = []

            for index in range(
                len(
                    records
                )
            ):
                bm25_score = (
                    self._bm25_score(
                        query_tokens=(
                            query_tokens
                        ),
                        document_term_frequency=(
                            document_term_frequencies[
                                index
                            ]
                        ),
                        document_length=(
                            document_lengths[
                                index
                            ]
                        ),
                        average_document_length=(
                            average_document_length
                        ),
                        document_frequency=(
                            document_frequency
                        ),
                        document_count=len(
                            records
                        ),
                    )
                )

                coverage = (
                    self._query_coverage(
                        query_tokens=(
                            query_tokens
                        ),
                        document_tokens=(
                            document_tokens[
                                index
                            ]
                        ),
                    )
                )

                if (
                    bm25_score <= 0.0
                    or coverage < 0.05
                ):
                    continue

                ranked_results.append(
                    (
                        bm25_score,
                        coverage,
                        index,
                    )
                )

            ranked_results.sort(
                key=lambda item: (
                    item[0],
                    item[1],
                ),
                reverse=True,
            )

            for rank, (
                bm25_score,
                coverage,
                record_index,
            ) in enumerate(
                ranked_results[
                    :LEXICAL_RESULT_LIMIT
                ],
                start=1,
            ):
                (
                    chunk_id,
                    document_text,
                    metadata,
                    _,
                ) = records[
                    record_index
                ]

                candidate = (
                    candidate_data.setdefault(
                        chunk_id,
                        {
                            "text": (
                                document_text
                            ),
                            "metadata": dict(
                                metadata
                            ),
                            "bm25_score": 0.0,
                            "coverage": 0.0,
                            "lexical_rrf": 0.0,
                            "query": (
                                query_variant
                            ),
                        },
                    )
                )

                previous_coverage = float(
                    candidate[
                        "coverage"
                    ]
                )

                candidate[
                    "bm25_score"
                ] = max(
                    float(
                        candidate[
                            "bm25_score"
                        ]
                    ),
                    bm25_score,
                )

                candidate[
                    "coverage"
                ] = max(
                    previous_coverage,
                    coverage,
                )

                candidate[
                    "lexical_rrf"
                ] = (
                    float(
                        candidate[
                            "lexical_rrf"
                        ]
                    )
                    + 1.0
                    / (
                        RRF_K
                        + rank
                    )
                )

                if (
                    coverage
                    >= previous_coverage
                ):
                    candidate[
                        "query"
                    ] = query_variant

        if not candidate_data:
            return []

        maximum_bm25 = max(
            float(
                candidate[
                    "bm25_score"
                ]
            )
            for candidate
            in candidate_data.values()
        )

        lexical_results: list[
            VectorSearchResult
        ] = []

        for chunk_id, candidate in (
            candidate_data.items()
        ):
            normalized_bm25 = (
                float(
                    candidate[
                        "bm25_score"
                    ]
                )
                / maximum_bm25
                if maximum_bm25 > 0
                else 0.0
            )

            metadata = dict(
                candidate[
                    "metadata"
                ]
            )

            metadata[
                "lexical_score"
            ] = round(
                normalized_bm25,
                6,
            )

            metadata[
                "lexical_coverage"
            ] = round(
                float(
                    candidate[
                        "coverage"
                    ]
                ),
                6,
            )

            metadata[
                "lexical_rrf"
            ] = float(
                candidate[
                    "lexical_rrf"
                ]
            )

            metadata[
                "lexical_query"
            ] = str(
                candidate[
                    "query"
                ]
            )

            lexical_results.append(
                VectorSearchResult(
                    rank=0,
                    chunk_id=(
                        chunk_id
                    ),
                    text=str(
                        candidate[
                            "text"
                        ]
                    ),
                    distance=1.0,
                    relevance_score=0.0,
                    metadata=metadata,
                )
            )

        return lexical_results

    # -----------------------------------------------------
    # Candidate merging
    # -----------------------------------------------------

    @staticmethod
    def _merge_candidates(
        dense_candidates: Sequence[
            VectorSearchResult
        ],
        lexical_candidates: Sequence[
            VectorSearchResult
        ],
    ) -> list[VectorSearchResult]:
        """
        Merge dense and lexical candidates by chunk ID.
        """
        merged: dict[
            str,
            VectorSearchResult,
        ] = {
            candidate.chunk_id: candidate
            for candidate in dense_candidates
        }

        for lexical_candidate in (
            lexical_candidates
        ):
            existing = merged.get(
                lexical_candidate.chunk_id
            )

            if existing is None:
                merged[
                    lexical_candidate.chunk_id
                ] = lexical_candidate

                continue

            metadata = dict(
                existing.metadata
            )

            metadata.update(
                lexical_candidate.metadata
            )

            merged[
                lexical_candidate.chunk_id
            ] = VectorSearchResult(
                rank=existing.rank,
                chunk_id=(
                    existing.chunk_id
                ),
                text=existing.text,
                distance=(
                    existing.distance
                ),
                relevance_score=(
                    existing.relevance_score
                ),
                metadata=metadata,
            )

        return list(
            merged.values()
        )

    # -----------------------------------------------------
    # Metadata and intent scoring
    # -----------------------------------------------------

    @classmethod
    def _metadata_match_score(
        cls,
        query: str,
        metadata: dict[str, Any],
    ) -> float:
        """
        Measure query-subject coverage in document
        title, topic, and keywords.
        """
        metadata_text = (
            cls._metadata_text(
                metadata
            )
        )

        if not metadata_text:
            return 0.0

        subject = (
            cls._extract_query_subject(
                query
            )
        )

        normalized_subject = (
            cls.normalize_for_comparison(
                subject
            )
        )

        normalized_metadata = (
            cls.normalize_for_comparison(
                metadata_text
            )
        )

        if (
            normalized_subject
            and normalized_subject
            in normalized_metadata
        ):
            return 1.0

        subject_tokens = (
            cls._character_tokens(
                subject
            )
        )

        metadata_tokens = (
            cls._character_tokens(
                metadata_text
            )
        )

        return cls._query_coverage(
            subject_tokens,
            metadata_tokens,
        )

    @classmethod
    def _subject_body_match_score(
        cls,
        query: str,
        body_text: str,
    ) -> float:
        """
        Measure query-subject coverage in factual body text.
        """
        subject = (
            cls._extract_query_subject(
                query
            )
        )

        if not subject:
            return 0.0

        normalized_subject = (
            cls.normalize_for_comparison(
                subject
            )
        )

        normalized_body = (
            cls.normalize_for_comparison(
                body_text
            )
        )

        if (
            normalized_subject
            and normalized_subject
            in normalized_body
        ):
            return 1.0

        return cls._query_coverage(
            cls._character_tokens(
                subject
            ),
            cls._character_tokens(
                body_text
            ),
        )

    @classmethod
    def _intent_bonus(
        cls,
        query: str,
        body_text: str,
    ) -> float:
        """
        Add small bonuses when a chunk contains evidence
        matching the type of question.
        """
        bonus = 0.0

        if (
            cls._contains_any_term(
                query,
                DEFINITION_QUERY_TERMS,
            )
            and cls._contains_any_term(
                body_text,
                DEFINITION_EVIDENCE_TERMS,
            )
        ):
            bonus += 0.05

        if (
            cls._contains_any_term(
                query,
                ROLE_QUERY_TERMS,
            )
            and cls._contains_any_term(
                body_text,
                ROLE_EVIDENCE_TERMS,
            )
        ):
            bonus += 0.05

        if (
            cls._contains_any_term(
                query,
                IMPORTANCE_QUERY_TERMS,
            )
            and cls._contains_any_term(
                body_text,
                IMPORTANCE_EVIDENCE_TERMS,
            )
        ):
            bonus += 0.04

        if (
            cls._contains_any_term(
                query,
                PROCESS_QUERY_TERMS,
            )
            and cls._contains_any_term(
                body_text,
                PROCESS_EVIDENCE_TERMS,
            )
        ):
            bonus += 0.05

        if (
            cls._contains_any_term(
                query,
                COUNT_QUERY_TERMS,
            )
            and NUMBER_PATTERN.search(
                body_text
            )
        ):
            bonus += 0.03

        if (
            cls._contains_any_term(
                query,
                DATE_QUERY_TERMS,
            )
            and YEAR_PATTERN.search(
                body_text
            )
        ):
            bonus += 0.03

        if (
            cls._contains_any_term(
                query,
                COMPARISON_QUERY_TERMS,
            )
            and cls._contains_any_term(
                body_text,
                (
                    "ខុសគ្នា",
                    "ផ្ទុយ",
                    "ចំណែក",
                    "រីឯ",
                ),
            )
        ):
            bonus += 0.04

        return min(
            bonus,
            0.10,
        )

    # -----------------------------------------------------
    # Hybrid fusion
    # -----------------------------------------------------

    @classmethod
    def _fuse_results(
        cls,
        query: str,
        candidates: Sequence[
            VectorSearchResult
        ],
    ) -> list[VectorSearchResult]:
        """
        Combine semantic, lexical, metadata, and
        question-intent evidence.
        """
        if not candidates:
            return []

        maximum_dense_rrf = max(
            float(
                candidate.metadata.get(
                    "dense_rrf",
                    0.0,
                )
            )
            for candidate in candidates
        )

        maximum_lexical_rrf = max(
            float(
                candidate.metadata.get(
                    "lexical_rrf",
                    0.0,
                )
            )
            for candidate in candidates
        )

        fused_results: list[
            VectorSearchResult
        ] = []

        for candidate in candidates:
            dense_rrf = float(
                candidate.metadata.get(
                    "dense_rrf",
                    0.0,
                )
            )

            lexical_rrf = float(
                candidate.metadata.get(
                    "lexical_rrf",
                    0.0,
                )
            )

            dense_rank_score = (
                dense_rrf
                / maximum_dense_rrf
                if maximum_dense_rrf > 0
                else 0.0
            )

            lexical_rank_score = (
                lexical_rrf
                / maximum_lexical_rrf
                if maximum_lexical_rrf > 0
                else 0.0
            )

            dense_score = max(
                0.0,
                min(
                    1.0,
                    float(
                        candidate.metadata.get(
                            "dense_score",
                            candidate.relevance_score,
                        )
                    ),
                ),
            )

            lexical_score = max(
                0.0,
                min(
                    1.0,
                    float(
                        candidate.metadata.get(
                            "lexical_score",
                            0.0,
                        )
                    ),
                ),
            )

            lexical_coverage = max(
                0.0,
                min(
                    1.0,
                    float(
                        candidate.metadata.get(
                            "lexical_coverage",
                            0.0,
                        )
                    ),
                ),
            )

            body_text = (
                cls.extract_body_text(
                    candidate.text
                )
            )

            metadata_match = (
                cls._metadata_match_score(
                    query,
                    candidate.metadata,
                )
            )

            subject_body_match = (
                cls._subject_body_match_score(
                    query,
                    body_text,
                )
            )

            intent_bonus = (
                cls._intent_bonus(
                    query,
                    body_text,
                )
            )

            hybrid_score = (
                DENSE_SCORE_WEIGHT
                * dense_score
                + DENSE_RANK_WEIGHT
                * dense_rank_score
                + LEXICAL_RANK_WEIGHT
                * lexical_rank_score
                + LEXICAL_SCORE_WEIGHT
                * lexical_score
                + LEXICAL_COVERAGE_WEIGHT
                * lexical_coverage
                + METADATA_MATCH_WEIGHT
                * metadata_match
                + 0.05
                * subject_body_match
                + intent_bonus
            )

            hybrid_score = max(
                0.0,
                min(
                    1.0,
                    hybrid_score,
                ),
            )

            metadata = dict(
                candidate.metadata
            )

            metadata[
                "dense_rank_score"
            ] = round(
                dense_rank_score,
                6,
            )

            metadata[
                "lexical_rank_score"
            ] = round(
                lexical_rank_score,
                6,
            )

            metadata[
                "metadata_match_score"
            ] = round(
                metadata_match,
                6,
            )

            metadata[
                "subject_body_match_score"
            ] = round(
                subject_body_match,
                6,
            )

            metadata[
                "hybrid_score"
            ] = round(
                hybrid_score,
                6,
            )

            metadata[
                "rerank_score"
            ] = round(
                hybrid_score,
                6,
            )

            fused_results.append(
                VectorSearchResult(
                    rank=candidate.rank,
                    chunk_id=(
                        candidate.chunk_id
                    ),
                    text=candidate.text,
                    distance=(
                        candidate.distance
                    ),
                    relevance_score=(
                        dense_score
                    ),
                    metadata=metadata,
                )
            )

        return sorted(
            fused_results,
            key=lambda result: (
                float(
                    result.metadata.get(
                        "hybrid_score",
                        0.0,
                    )
                ),
                float(
                    result.metadata.get(
                        "dense_score",
                        result.relevance_score,
                    )
                ),
            ),
            reverse=True,
        )

    # -----------------------------------------------------
    # Evidence filtering
    # -----------------------------------------------------

    def _is_usable_result(
        self,
        result: VectorSearchResult,
    ) -> bool:
        """
        Reject weak, unrelated, or metadata-only results.
        """
        body_text = self.extract_body_text(
            result.text
        )

        if (
            len(
                body_text.strip()
            )
            < self.minimum_characters
        ):
            return False

        if not result.source:
            return False

        if (
            result.content_type
            != DEFAULT_CONTENT_TYPE
        ):
            return False

        dense_score = float(
            result.metadata.get(
                "dense_score",
                result.relevance_score,
            )
        )

        lexical_coverage = float(
            result.metadata.get(
                "lexical_coverage",
                0.0,
            )
        )

        metadata_match = float(
            result.metadata.get(
                "metadata_match_score",
                0.0,
            )
        )

        subject_body_match = float(
            result.metadata.get(
                "subject_body_match_score",
                0.0,
            )
        )

        if (
            dense_score
            >= self.minimum_relevance_score
        ):
            return True

        near_threshold = max(
            0.0,
            self.minimum_relevance_score
            - 0.08,
        )

        if (
            dense_score >= near_threshold
            and (
                lexical_coverage
                >= LEXICAL_COVERAGE_THRESHOLD
                or metadata_match >= 0.55
                or subject_body_match >= 0.55
            )
        ):
            return True

        if (
            lexical_coverage
            >= LEXICAL_ONLY_COVERAGE_THRESHOLD
            and metadata_match >= 0.55
            and subject_body_match >= 0.35
        ):
            return True

        return False

    # -----------------------------------------------------
    # Duplicate removal
    # -----------------------------------------------------

    @classmethod
    def are_near_duplicates(
        cls,
        first_text: str,
        second_text: str,
    ) -> bool:
        """
        Detect repeated or highly overlapping body text.
        """
        first = (
            cls.normalize_for_comparison(
                cls.extract_body_text(
                    first_text
                )
            )
        )

        second = (
            cls.normalize_for_comparison(
                cls.extract_body_text(
                    second_text
                )
            )
        )

        if not first or not second:
            return False

        if first == second:
            return True

        shorter = (
            first
            if len(first) <= len(
                second
            )
            else second
        )

        longer = (
            second
            if len(first) <= len(
                second
            )
            else first
        )

        length_ratio = (
            len(shorter)
            / len(longer)
        )

        if length_ratio < 0.80:
            return False

        return shorter in longer

    def _remove_duplicates(
        self,
        results: Sequence[
            VectorSearchResult
        ],
    ) -> list[VectorSearchResult]:
        """
        Remove repeated and near-duplicate chunks.
        """
        unique_results: list[
            VectorSearchResult
        ] = []

        seen_chunk_ids: set[str] = set()

        for result in results:
            if (
                result.chunk_id
                in seen_chunk_ids
            ):
                continue

            duplicate = any(
                self.are_near_duplicates(
                    result.text,
                    existing.text,
                )
                for existing
                in unique_results
            )

            if duplicate:
                continue

            unique_results.append(
                result
            )

            seen_chunk_ids.add(
                result.chunk_id
            )

        return unique_results

    # -----------------------------------------------------
    # Result diversity
    # -----------------------------------------------------

    @staticmethod
    def _document_identity(
        result: VectorSearchResult,
    ) -> str:
        """
        Return a stable document identity.
        """
        return (
            result.document_id.strip()
            or result.source_path.strip()
            or result.source.strip()
            or result.chunk_id.strip()
        )

    def _select_diverse_results(
        self,
        results: Sequence[
            VectorSearchResult
        ],
        top_k: int,
    ) -> list[VectorSearchResult]:
        """
        Limit repeated chunks from one document while
        allowing enough chunks for a full explanation.
        """
        selected: list[
            VectorSearchResult
        ] = []

        document_counts: Counter[
            str
        ] = Counter()

        for result in results:
            identity = (
                self._document_identity(
                    result
                )
            )

            if (
                document_counts[
                    identity
                ]
                >= MAX_CHUNKS_PER_DOCUMENT
            ):
                continue

            selected.append(
                result
            )

            document_counts[
                identity
            ] += 1

            if (
                len(selected)
                >= top_k
            ):
                break

        if len(selected) < top_k:
            selected_ids = {
                result.chunk_id
                for result in selected
            }

            for result in results:
                if (
                    result.chunk_id
                    in selected_ids
                ):
                    continue

                selected.append(
                    result
                )

                selected_ids.add(
                    result.chunk_id
                )

                if (
                    len(selected)
                    >= top_k
                ):
                    break

        return selected

    @staticmethod
    def _reassign_ranks(
        results: Sequence[
            VectorSearchResult
        ],
    ) -> list[VectorSearchResult]:
        """
        Assign continuous final result ranks.
        """
        return [
            VectorSearchResult(
                rank=rank,
                chunk_id=(
                    result.chunk_id
                ),
                text=result.text,
                distance=(
                    result.distance
                ),
                relevance_score=(
                    result.relevance_score
                ),
                metadata=result.metadata,
            )
            for rank, result in enumerate(
                results,
                start=1,
            )
        ]

    # -----------------------------------------------------
    # Context construction
    # -----------------------------------------------------

    def build_context(
        self,
        results: Sequence[
            VectorSearchResult
        ],
    ) -> str:
        """
        Build LLM context from factual body text only.

        Title, topic, and keywords support retrieval, but the
        repeated metadata header is removed before the content
        is sent to the language model.
        """
        context_blocks: list[str] = []
        current_length = 0

        for result in results:
            body_text = (
                self.extract_body_text(
                    result.text
                )
            )

            if not body_text:
                continue

            title = result.title.strip()
            source = result.source.strip()

            label_lines = [
                f"[កំណាត់ឯកសារ "
                f"{result.rank}]"
            ]

            if title:
                label_lines.append(
                    f"ចំណងជើងឯកសារ៖ "
                    f"{title}"
                )

            if source:
                label_lines.append(
                    f"ឯកសារ៖ {source}"
                )

            label_lines.append(
                "ខ្លឹមសារដែលអាចប្រើ"
                "ជាភស្តុតាង៖"
            )

            block = (
                "\n".join(
                    label_lines
                )
                + "\n"
                + body_text
            )

            additional_length = len(
                block
            )

            if context_blocks:
                additional_length += 2

            if (
                context_blocks
                and current_length
                + additional_length
                > self.maximum_context_characters
            ):
                break

            context_blocks.append(
                block
            )

            current_length += (
                additional_length
            )

        return "\n\n".join(
            context_blocks
        )

    # -----------------------------------------------------
    # Main retrieval
    # -----------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        where: dict[str, Any] | None = None,
    ) -> RetrievalResponse:
        """
        Retrieve grounded evidence using hybrid search.
        """
        cleaned_query = self.normalize_text(
            query
        )

        if not cleaned_query:
            raise ValueError(
                "The retrieval query cannot be empty."
            )

        try:
            validated_top_k = int(
                top_k
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                "top_k must be an integer."
            ) from error

        if validated_top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        candidate_count = max(
            validated_top_k,
            validated_top_k
            * self.candidate_multiplier,
        )

        effective_where = (
            self._combine_where_filter(
                where
            )
        )

        query_variants = (
            self._build_query_variants(
                cleaned_query
            )
        )

        dense_candidates = (
            self._retrieve_dense_candidates(
                query_variants=(
                    query_variants
                ),
                top_k=candidate_count,
                where=effective_where,
            )
        )

        lexical_candidates = (
            self._retrieve_lexical_candidates(
                query_variants=(
                    query_variants
                ),
                where=effective_where,
            )
        )

        merged_candidates = (
            self._merge_candidates(
                dense_candidates=(
                    dense_candidates
                ),
                lexical_candidates=(
                    lexical_candidates
                ),
            )
        )

        fused_candidates = (
            self._fuse_results(
                query=cleaned_query,
                candidates=(
                    merged_candidates
                ),
            )
        )

        usable_candidates = [
            result
            for result
            in fused_candidates
            if self._is_usable_result(
                result
            )
        ]

        unique_candidates = (
            self._remove_duplicates(
                usable_candidates
            )
        )

        selected_results = (
            self._select_diverse_results(
                unique_candidates,
                top_k=validated_top_k,
            )
        )

        selected_results = (
            self._reassign_ranks(
                selected_results
            )
        )

        if not selected_results:
            return RetrievalResponse(
                query=cleaned_query,
                results=[],
                context="",
                has_sufficient_evidence=False,
                message=(
                    NO_INFORMATION_MESSAGE
                ),
            )

        context = self.build_context(
            selected_results
        )

        if not context.strip():
            return RetrievalResponse(
                query=cleaned_query,
                results=[],
                context="",
                has_sufficient_evidence=False,
                message=(
                    NO_INFORMATION_MESSAGE
                ),
            )

        return RetrievalResponse(
            query=cleaned_query,
            results=selected_results,
            context=context,
            has_sufficient_evidence=True,
            message="",
        )

    def warm_up(self) -> None:
        """
        Fully initialize the embedding model, Chroma,
        and retrieval pipeline.
        """
        stored_count = (
            self.vector_store.count()
        )

        if stored_count < 1:
            raise RuntimeError(
                "The vector collection is empty. "
                "Run python ingest.py first."
            )

        self.vector_store.embedding_service.warm_up()

        response = self.retrieve(
            query=(
                "តើរដ្ឋបាលសាធារណៈ"
                "មានន័យដូចម្តេច?"
            ),
            top_k=3,
        )

        if not response.has_sufficient_evidence:
            raise RuntimeError(
                "Retriever warm-up returned "
                "no usable evidence."
            )
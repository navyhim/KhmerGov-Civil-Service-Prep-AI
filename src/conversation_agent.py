from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from src.config import (
    DEFAULT_TOP_K,
    MIN_RELEVANCE_SCORE,
)
from src.llm_service import (
    LLMResponse,
    LLMService,
)
from src.retriever import (
    RetrievalResponse,
    RetrieverService,
)
from src.vector_store import VectorSearchResult


NO_INFORMATION_MESSAGE = (
    "រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់"
    "នៅក្នុងឯកសារដែលបានដាក់បញ្ចូលទេ។"
)

MAX_RETRY_TOP_K = 10
MAX_SOURCE_DOCUMENTS = 5

MIN_SUBJECT_SUPPORT_SCORE = 0.25
STRONG_LEXICAL_COVERAGE = 0.65


@dataclass(frozen=True)
class AgentAnswer:
    """
    Final grounded answer returned by the agent.
    """

    question: str
    answer: str
    sources: list[VectorSearchResult]
    retrieval_succeeded: bool
    generation_succeeded: bool
    best_relevance_score: float
    error: str = ""

    @property
    def has_sources(self) -> bool:
        """
        Return True when supporting sources exist.
        """
        return bool(
            self.sources
        )

    @property
    def succeeded(self) -> bool:
        """
        Return True when retrieval and generation
        both succeeded.
        """
        return (
            self.retrieval_succeeded
            and self.generation_succeeded
        )


class ConversationAgent:
    """
    Coordinate knowledge retrieval and grounded
    Khmer answer generation.

    Unrelated questions return the strict
    no-information response.
    """

    def __init__(
        self,
        retriever: RetrieverService | None = None,
        llm_service: LLMService | None = None,
    ) -> None:
        self.retriever = (
            retriever
            if retriever is not None
            else RetrieverService()
        )

        self.llm_service = (
            llm_service
            if llm_service is not None
            else LLMService()
        )

    def answer_question(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> AgentAnswer:
        """
        Retrieve reliable evidence and generate one
        grounded Khmer answer.
        """
        cleaned_question = (
            self._normalize_question(
                question
            )
        )

        if not cleaned_question:
            raise ValueError(
                "The question cannot be empty."
            )

        validated_top_k = (
            self._validate_top_k(
                top_k
            )
        )

        retrieval = (
            self._retrieve_with_retry(
                question=cleaned_question,
                top_k=validated_top_k,
            )
        )

        if (
            not retrieval.has_sufficient_evidence
            or not self._retrieval_matches_question(
                retrieval
            )
        ):
            return (
                self._create_no_information_answer(
                    question=cleaned_question,
                    retrieval=retrieval,
                )
            )

        generation = (
            self._generate_answer(
                question=cleaned_question,
                retrieval=retrieval,
            )
        )

        if (
            generation.success
            and self._answer_has_no_information(
                generation.content
            )
        ):
            return (
                self._create_no_information_answer(
                    question=cleaned_question,
                    retrieval=retrieval,
                )
            )

        if self._is_valid_generation(
            generation
        ):
            return (
                self._create_success_answer(
                    question=cleaned_question,
                    retrieval=retrieval,
                    generation=generation,
                )
            )

        return (
            self._create_generation_failure_answer(
                question=cleaned_question,
                retrieval=retrieval,
                generation=generation,
            )
        )

    def _retrieve_with_retry(
        self,
        question: str,
        top_k: int,
    ) -> RetrievalResponse:
        """
        Retrieve evidence and retry once with more
        candidates when the initial evidence is weak
        or unrelated.
        """
        initial_retrieval = (
            self.retriever.retrieve(
                query=question,
                top_k=top_k,
            )
        )

        if (
            initial_retrieval
            .has_sufficient_evidence
            and self._retrieval_matches_question(
                initial_retrieval
            )
        ):
            return initial_retrieval

        retry_top_k = min(
            max(
                top_k * 2,
                top_k + 2,
            ),
            MAX_RETRY_TOP_K,
        )

        if retry_top_k <= top_k:
            return initial_retrieval

        retry_retrieval = (
            self.retriever.retrieve(
                query=question,
                top_k=retry_top_k,
            )
        )

        if (
            retry_retrieval
            .has_sufficient_evidence
            and self._retrieval_matches_question(
                retry_retrieval
            )
        ):
            return retry_retrieval

        if (
            retry_retrieval.best_score
            > initial_retrieval.best_score
        ):
            return retry_retrieval

        return initial_retrieval

    def _generate_answer(
        self,
        question: str,
        retrieval: RetrievalResponse,
    ) -> LLMResponse:
        """
        Generate an answer using only retrieved context.
        """
        return (
            self.llm_service
            .generate_grounded_answer(
                question=question,
                context=retrieval.context,
            )
        )

    @classmethod
    def _retrieval_matches_question(
        cls,
        retrieval: RetrievalResponse,
    ) -> bool:
        """
        Reject results that are semantically related to
        general administration but do not support the
        actual subject of the question.

        The retriever stores subject, metadata, lexical,
        and dense scores in result metadata.
        """
        if not retrieval.results:
            return False

        support_keys = (
            "subject_body_match_score",
            "metadata_match_score",
            "lexical_coverage",
            "dense_score",
        )

        metadata_scores_available = any(
            any(
                key in result.metadata
                for key in support_keys
            )
            for result in retrieval.results
        )

        # Compatibility fallback for an older retriever
        # that does not yet provide detailed scores.
        if not metadata_scores_available:
            return (
                retrieval.has_sufficient_evidence
            )

        for result in retrieval.results[:3]:
            dense_score = cls._safe_float(
                result.metadata.get(
                    "dense_score",
                    result.relevance_score,
                )
            )

            subject_body_score = cls._safe_float(
                result.metadata.get(
                    "subject_body_match_score",
                    0.0,
                )
            )

            metadata_match_score = cls._safe_float(
                result.metadata.get(
                    "metadata_match_score",
                    0.0,
                )
            )

            lexical_coverage = cls._safe_float(
                result.metadata.get(
                    "lexical_coverage",
                    0.0,
                )
            )

            subject_support = max(
                subject_body_score,
                metadata_match_score,
            )

            if (
                dense_score
                >= MIN_RELEVANCE_SCORE
                and subject_support
                >= MIN_SUBJECT_SUPPORT_SCORE
            ):
                return True

            if (
                lexical_coverage
                >= STRONG_LEXICAL_COVERAGE
                and subject_support
                >= MIN_SUBJECT_SUPPORT_SCORE
            ):
                return True

        return False

    @staticmethod
    def _safe_float(
        value: object,
        default: float = 0.0,
    ) -> float:
        """
        Convert a score safely to float.
        """
        try:
            return float(
                value
            )

        except (
            TypeError,
            ValueError,
        ):
            return default

    def _is_valid_generation(
        self,
        generation: LLMResponse,
    ) -> bool:
        """
        Check whether the model produced a usable
        grounded answer.
        """
        if not generation.success:
            return False

        content = self._clean_answer(
            generation.content
        )

        if not content:
            return False

        if self._answer_has_no_information(
            content
        ):
            return False

        return True

    def _create_success_answer(
        self,
        question: str,
        retrieval: RetrievalResponse,
        generation: LLMResponse,
    ) -> AgentAnswer:
        """
        Create a successful answer with unique sources.
        """
        sources = self._select_unique_sources(
            retrieval.results
        )

        return AgentAnswer(
            question=question,
            answer=self._clean_answer(
                generation.content
            ),
            sources=sources,
            retrieval_succeeded=True,
            generation_succeeded=True,
            best_relevance_score=max(
                0.0,
                float(
                    retrieval.best_score
                ),
            ),
            error="",
        )

    def _create_no_information_answer(
        self,
        question: str,
        retrieval: RetrievalResponse,
    ) -> AgentAnswer:
        """
        Return the strict no-information response.

        Sources are intentionally hidden because the
        retrieved documents do not reliably support
        the question.
        """
        return AgentAnswer(
            question=question,
            answer=NO_INFORMATION_MESSAGE,
            sources=[],
            retrieval_succeeded=False,
            generation_succeeded=False,
            best_relevance_score=max(
                0.0,
                float(
                    retrieval.best_score
                ),
            ),
            error="",
        )

    def _create_generation_failure_answer(
        self,
        question: str,
        retrieval: RetrievalResponse,
        generation: LLMResponse,
    ) -> AgentAnswer:
        """
        Return a system failure only when retrieval was
        reliable but the language model failed.
        """
        generation_error = (
            generation.error.strip()
            if generation.error
            else (
                "The language model did not return "
                "a complete usable answer."
            )
        )

        return AgentAnswer(
            question=question,
            answer=NO_INFORMATION_MESSAGE,
            sources=[],
            retrieval_succeeded=True,
            generation_succeeded=False,
            best_relevance_score=max(
                0.0,
                float(
                    retrieval.best_score
                ),
            ),
            error=generation_error,
        )

    @staticmethod
    def _select_unique_sources(
        results: list[VectorSearchResult],
    ) -> list[VectorSearchResult]:
        """
        Return one citation per TXT document.
        """
        selected_sources: list[
            VectorSearchResult
        ] = []

        seen_sources: set[str] = set()

        for result in results:
            source_key = (
                result.document_id.strip()
                or result.source_path.strip()
                or result.source.strip()
                or result.chunk_id.strip()
            )

            if source_key in seen_sources:
                continue

            seen_sources.add(
                source_key
            )

            selected_sources.append(
                result
            )

            if (
                len(selected_sources)
                >= MAX_SOURCE_DOCUMENTS
            ):
                break

        return selected_sources

    @staticmethod
    def _validate_top_k(
        top_k: int,
    ) -> int:
        """
        Validate the requested retrieval result count.
        """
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

        return min(
            validated_top_k,
            MAX_RETRY_TOP_K,
        )

    @staticmethod
    def _normalize_question(
        question: str,
    ) -> str:
        """
        Normalize Khmer Unicode and whitespace.
        """
        if not isinstance(
            question,
            str,
        ):
            raise TypeError(
                "The question must be a string."
            )

        normalized_question = (
            unicodedata.normalize(
                "NFC",
                question,
            )
        )

        for character in (
            "\u200b",
            "\ufeff",
            "\u00ad",
        ):
            normalized_question = (
                normalized_question.replace(
                    character,
                    "",
                )
            )

        normalized_question = re.sub(
            r"\s+",
            " ",
            normalized_question,
        )

        return normalized_question.strip()

    @staticmethod
    def _clean_answer(
        answer: str,
    ) -> str:
        """
        Normalize generated Khmer text while preserving
        paragraphs.
        """
        if not isinstance(
            answer,
            str,
        ):
            return ""

        cleaned_answer = (
            unicodedata.normalize(
                "NFC",
                answer,
            )
        )

        for character in (
            "\u200b",
            "\ufeff",
            "\u00ad",
        ):
            cleaned_answer = (
                cleaned_answer.replace(
                    character,
                    "",
                )
            )

        cleaned_answer = (
            cleaned_answer.replace(
                "\r\n",
                "\n",
            )
        )

        cleaned_answer = (
            cleaned_answer.replace(
                "\r",
                "\n",
            )
        )

        cleaned_answer = re.sub(
            r"[ \t]+",
            " ",
            cleaned_answer,
        )

        cleaned_answer = re.sub(
            r" *\n *",
            "\n",
            cleaned_answer,
        )

        cleaned_answer = re.sub(
            r"\n{3,}",
            "\n\n",
            cleaned_answer,
        )

        return cleaned_answer.strip()

    @staticmethod
    def _answer_has_no_information(
        answer: str,
    ) -> bool:
        """
        Detect no-information responses from the model.
        """
        if not isinstance(
            answer,
            str,
        ):
            return False

        normalized_answer = (
            unicodedata.normalize(
                "NFC",
                answer,
            )
        )

        compact_answer = "".join(
            normalized_answer.split()
        )

        no_information_markers = (
            NO_INFORMATION_MESSAGE,
            "រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់",
            "មិនមានព័ត៌មានគ្រប់គ្រាន់",
            "មិនអាចរកឃើញចម្លើយ",
            "ឯកសារមិនមានព័ត៌មានគ្រប់គ្រាន់",
            "មិនអាចឆ្លើយបានដោយផ្អែកលើឯកសារ",
            "បរិបទមិនមានព័ត៌មានគ្រប់គ្រាន់",
            "ព័ត៌មានដែលបានផ្តល់មិនគ្រប់គ្រាន់",
        )

        return any(
            "".join(
                marker.split()
            )
            in compact_answer
            for marker
            in no_information_markers
        )
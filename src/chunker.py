from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha1
import re
import unicodedata

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_CONTENT_TYPE,
)


SENTENCE_BOUNDARY_PATTERN = re.compile(
    r"(?<=[។!?])\s+"
)

SECTION_HEADING_PATTERN = re.compile(
    r"^\s*(?:"
    r"[០-៩0-9]+(?:\.[០-៩0-9]+)*[\.\)]?"
    r"|ផ្នែកទី"
    r"|ជំពូកទី"
    r"|មេរៀនទី"
    r"|សេចក្តីផ្តើម"
    r"|សេចក្តីសន្និដ្ឋាន"
    r"|និយមន័យ"
    r"|គោលបំណង"
    r"|គោលដៅ"
    r"|គោលការណ៍"
    r"|តួនាទី"
    r"|សារៈសំខាន់"
    r"|ប្រភេទ"
    r"|ដំណើរការ"
    r"|មូលដ្ឋាន"
    r"|ការវាយតម្លៃ"
    r"|ការគ្រប់គ្រង"
    r"|ការអភិវឌ្ឍ"
    r"|ការការពារ"
    r"|ការត្រួតពិនិត្យ"
    r"|ការអនុវត្ត"
    r"|សិទ្ធិ"
    r"|កាតព្វកិច្ច"
    r")"
)

BOILERPLATE_MARKERS = (
    "ឯកសារនេះបម្លែងសំណួរពហុចម្លើយ",
    "ឯកសារនេះត្រូវបានរៀបរៀងឡើងវិញ",
    "ឯកសារនេះត្រូវបានរៀបចំឡើងវិញ",
    "ប្រភពដើមស្រាវជ្រាវដោយ",
    "សេចក្តីសម្គាល់៖ ខ្លឹមសារនេះ",
    "សម្រាប់អាន សិក្សា និងបង្រៀន",
)


@dataclass(frozen=True)
class DocumentChunk:
    """
    Represents one searchable chunk created from
    a UTF-8 Khmer TXT document.
    """

    chunk_id: str
    document_id: str
    source: str
    source_path: str
    title: str
    topic: str
    keywords: str
    source_description: str
    language: str
    chunk_index: int
    content_type: str
    text: str
    character_count: int


def _normalize_text(
    text: str,
) -> str:
    """
    Normalize Khmer Unicode and unnecessary whitespace
    while preserving paragraph structure.
    """
    if not isinstance(text, str):
        raise TypeError(
            "Text must be a string."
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


def _contains_khmer(
    text: str,
) -> bool:
    """
    Return True when text contains Khmer characters.
    """
    return any(
        "\u1780" <= character <= "\u17ff"
        for character in text
    )


def _is_boilerplate_line(
    line: str,
) -> bool:
    """
    Detect document-preparation notes that should not
    become searchable RAG content.
    """
    normalized_line = _normalize_text(
        line
    )

    if not normalized_line:
        return True

    lowered_line = normalized_line.lower()

    return any(
        marker.lower() in lowered_line
        for marker in BOILERPLATE_MARKERS
    )


def _looks_like_heading(
    line: str,
) -> bool:
    """
    Detect short Khmer section headings.
    """
    normalized_line = _normalize_text(
        line
    )

    if not normalized_line:
        return False

    if len(normalized_line) > 140:
        return False

    if not _contains_khmer(
        normalized_line
    ):
        return False

    if normalized_line.endswith(
        (
            "។",
            "?",
            "!",
        )
    ):
        return False

    if SECTION_HEADING_PATTERN.match(
        normalized_line
    ):
        return True

    word_count = len(
        normalized_line.split()
    )

    return word_count <= 10


def _prepare_paragraphs(
    text: str,
) -> list[str]:
    """
    Convert TXT content into normalized paragraphs
    and section-heading units.
    """
    normalized_text = _normalize_text(
        text
    )

    if not normalized_text:
        return []

    paragraphs: list[str] = []
    current_lines: list[str] = []

    def flush_current_lines() -> None:
        if not current_lines:
            return

        paragraph = _normalize_text(
            " ".join(
                current_lines
            )
        )

        if paragraph:
            paragraphs.append(
                paragraph
            )

        current_lines.clear()

    for raw_line in normalized_text.splitlines():
        line = _normalize_text(
            raw_line
        )

        if not line:
            flush_current_lines()
            continue

        if _is_boilerplate_line(
            line
        ):
            flush_current_lines()
            continue

        if _looks_like_heading(
            line
        ):
            flush_current_lines()
            paragraphs.append(
                line
            )
            continue

        current_lines.append(
            line
        )

    flush_current_lines()

    unique_paragraphs: list[str] = []
    seen_paragraphs: set[str] = set()

    for paragraph in paragraphs:
        comparison_key = re.sub(
            r"\s+",
            "",
            paragraph,
        ).lower()

        if not comparison_key:
            continue

        if comparison_key in seen_paragraphs:
            continue

        seen_paragraphs.add(
            comparison_key
        )

        unique_paragraphs.append(
            paragraph
        )

    return unique_paragraphs


def _find_split_position(
    text: str,
    start: int,
    preferred_end: int,
) -> int:
    """
    Find a natural Khmer sentence or phrase boundary
    near the preferred split position.
    """
    minimum_position = (
        start
        + max(
            1,
            (
                preferred_end
                - start
            )
            // 2,
        )
    )

    candidates: list[int] = []

    for separator in (
        "។",
        "៖",
        ";",
        ",",
        " ",
        "\n",
    ):
        position = text.rfind(
            separator,
            minimum_position,
            preferred_end,
        )

        if position < minimum_position:
            continue

        if separator != " ":
            position += len(
                separator
            )

        candidates.append(
            position
        )

    if candidates:
        return max(
            candidates
        )

    return preferred_end


def _split_long_text(
    text: str,
    maximum_length: int,
    overlap: int,
) -> list[str]:
    """
    Split a long paragraph into natural overlapping
    text pieces.
    """
    normalized_text = _normalize_text(
        text
    )

    if not normalized_text:
        return []

    if len(normalized_text) <= maximum_length:
        return [
            normalized_text
        ]

    pieces: list[str] = []
    start = 0

    while start < len(
        normalized_text
    ):
        preferred_end = min(
            start + maximum_length,
            len(normalized_text),
        )

        if preferred_end >= len(
            normalized_text
        ):
            end = len(
                normalized_text
            )

        else:
            end = _find_split_position(
                text=normalized_text,
                start=start,
                preferred_end=(
                    preferred_end
                ),
            )

        piece = normalized_text[
            start:end
        ].strip()

        if piece:
            pieces.append(
                piece
            )

        if end >= len(
            normalized_text
        ):
            break

        next_start = max(
            end - overlap,
            start + 1,
        )

        start = next_start

    return pieces


def _create_text_units(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """
    Create paragraph-level and sentence-level units
    from Khmer theory text.
    """
    paragraphs = _prepare_paragraphs(
        text
    )

    units: list[str] = []

    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            units.append(
                paragraph
            )
            continue

        sentences = [
            sentence.strip()
            for sentence
            in SENTENCE_BOUNDARY_PATTERN.split(
                paragraph
            )
            if sentence.strip()
        ]

        if len(sentences) <= 1:
            units.extend(
                _split_long_text(
                    text=paragraph,
                    maximum_length=(
                        chunk_size
                    ),
                    overlap=(
                        chunk_overlap
                    ),
                )
            )
            continue

        for sentence in sentences:
            if len(sentence) <= chunk_size:
                units.append(
                    sentence
                )

            else:
                units.extend(
                    _split_long_text(
                        text=sentence,
                        maximum_length=(
                            chunk_size
                        ),
                        overlap=(
                            chunk_overlap
                        ),
                    )
                )

    return units


def _joined_length(
    units: list[str],
) -> int:
    """
    Calculate the character length of joined units.
    """
    return len(
        "\n\n".join(
            units
        )
    )


def _select_overlap_units(
    previous_units: list[str],
    chunk_overlap: int,
) -> list[str]:
    """
    Select trailing semantic units to repeat in
    the next chunk.
    """
    if chunk_overlap <= 0:
        return []

    selected_units: list[str] = []

    for unit in reversed(
        previous_units
    ):
        selected_units.insert(
            0,
            unit,
        )

        if (
            _joined_length(
                selected_units
            )
            >= chunk_overlap
        ):
            break

    return selected_units


def _fit_overlap_with_unit(
    overlap_units: list[str],
    next_unit: str,
    chunk_size: int,
) -> list[str]:
    """
    Remove excess overlap when the overlap and next
    unit would exceed the chunk-size limit.
    """
    fitted_overlap = list(
        overlap_units
    )

    while fitted_overlap:
        candidate_units = [
            *fitted_overlap,
            next_unit,
        ]

        if (
            _joined_length(
                candidate_units
            )
            <= chunk_size
        ):
            break

        fitted_overlap.pop(
            0
        )

    return fitted_overlap


def split_theory_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split factual Khmer theory text into overlapping
    semantic chunks.
    """
    if not isinstance(
        text,
        str,
    ):
        raise TypeError(
            "Text must be a string."
        )

    if not text.strip():
        return []

    if chunk_size < 200:
        raise ValueError(
            "chunk_size must be at least 200."
        )

    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller "
            "than chunk_size."
        )

    units = _create_text_units(
        text=text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []

    for unit in units:
        if not current_units:
            current_units.append(
                unit
            )
            continue

        candidate_units = [
            *current_units,
            unit,
        ]

        if (
            _joined_length(
                candidate_units
            )
            <= chunk_size
        ):
            current_units.append(
                unit
            )
            continue

        completed_chunk = "\n\n".join(
            current_units
        ).strip()

        if completed_chunk:
            chunks.append(
                completed_chunk
            )

        overlap_units = (
            _select_overlap_units(
                previous_units=(
                    current_units
                ),
                chunk_overlap=(
                    chunk_overlap
                ),
            )
        )

        overlap_units = (
            _fit_overlap_with_unit(
                overlap_units=(
                    overlap_units
                ),
                next_unit=unit,
                chunk_size=chunk_size,
            )
        )

        current_units = [
            *overlap_units,
            unit,
        ]

    if current_units:
        final_chunk = "\n\n".join(
            current_units
        ).strip()

        if final_chunk:
            chunks.append(
                final_chunk
            )

    unique_chunks: list[str] = []
    seen_chunks: set[str] = set()

    for chunk in chunks:
        normalized_chunk = _normalize_text(
            chunk
        )

        comparison_key = re.sub(
            r"\s+",
            "",
            normalized_chunk,
        ).lower()

        if not comparison_key:
            continue

        if comparison_key in seen_chunks:
            continue

        seen_chunks.add(
            comparison_key
        )

        unique_chunks.append(
            normalized_chunk
        )

    return unique_chunks


def _make_chunk_id(
    document_id: str,
    chunk_index: int,
    content_type: str,
    text: str,
) -> str:
    """
    Create a stable identifier for one TXT chunk.
    """
    identity = (
        f"{document_id}|"
        f"{chunk_index}|"
        f"{content_type}|"
        f"{text}"
    )

    text_hash = sha1(
        identity.encode(
            "utf-8"
        )
    ).hexdigest()[:12]

    return (
        f"{document_id}-"
        f"{chunk_index}-"
        f"{text_hash}"
    )


def _build_searchable_header(
    title: str,
    topic: str,
    keywords: str,
) -> str:
    """
    Build a short metadata header that is embedded
    together with each factual chunk.
    """
    header_lines: list[str] = []

    if title:
        header_lines.append(
            f"ចំណងជើង៖ {title}"
        )

    if topic:
        header_lines.append(
            f"ប្រធានបទ៖ {topic}"
        )

    if keywords:
        header_lines.append(
            f"ពាក្យគន្លឹះ៖ {keywords}"
        )

    return _normalize_text(
        "\n".join(
            header_lines
        )
    )


def chunk_text_document(
    *,
    document_id: str,
    source: str,
    source_path: str,
    title: str,
    topic: str,
    keywords: str,
    source_description: str,
    text: str,
    language: str = "km",
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """
    Create searchable chunks from one UTF-8 TXT
    knowledge document.
    """
    document_id = document_id.strip()
    source = source.strip()
    source_path = source_path.strip()

    title = _normalize_text(
        title
    )

    topic = _normalize_text(
        topic
    )

    keywords = _normalize_text(
        keywords
    )

    source_description = _normalize_text(
        source_description
    )

    language = language.strip() or "km"

    document_text = _normalize_text(
        text
    )

    if not document_id:
        raise ValueError(
            "Document ID cannot be empty."
        )

    if not source:
        raise ValueError(
            "Source filename cannot be empty."
        )

    if not source_path:
        source_path = source

    if not document_text:
        return []

    searchable_header = (
        _build_searchable_header(
            title=title,
            topic=topic,
            keywords=keywords,
        )
    )

    body_chunk_size = chunk_size

    if searchable_header:
        body_chunk_size = max(
            200,
            (
                chunk_size
                - len(searchable_header)
                - 2
            ),
        )

    body_chunk_overlap = min(
        chunk_overlap,
        max(
            0,
            body_chunk_size - 1,
        ),
    )

    theory_chunks = split_theory_text(
        text=document_text,
        chunk_size=body_chunk_size,
        chunk_overlap=(
            body_chunk_overlap
        ),
    )

    chunks: list[DocumentChunk] = []

    for chunk_index, body_text in enumerate(
        theory_chunks,
        start=1,
    ):
        if searchable_header:
            searchable_text = (
                f"{searchable_header}\n\n"
                f"{body_text}"
            )
        else:
            searchable_text = body_text

        searchable_text = _normalize_text(
            searchable_text
        )

        chunk_id = _make_chunk_id(
            document_id=document_id,
            chunk_index=chunk_index,
            content_type=(
                DEFAULT_CONTENT_TYPE
            ),
            text=searchable_text,
        )

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                source=source,
                source_path=source_path,
                title=title,
                topic=topic,
                keywords=keywords,
                source_description=(
                    source_description
                ),
                language=language,
                chunk_index=chunk_index,
                content_type=(
                    DEFAULT_CONTENT_TYPE
                ),
                text=searchable_text,
                character_count=len(
                    searchable_text
                ),
            )
        )

    return chunks


def summarize_chunks(
    chunks: list[DocumentChunk],
) -> dict[str, object]:
    """
    Create statistics describing generated TXT chunks.
    """
    content_type_counts = Counter(
        chunk.content_type
        for chunk in chunks
    )

    character_counts = [
        chunk.character_count
        for chunk in chunks
    ]

    average_characters = (
        sum(character_counts)
        / len(character_counts)
        if character_counts
        else 0
    )

    return {
        "documents": len(
            {
                chunk.document_id
                for chunk in chunks
            }
        ),
        "total_chunks": len(
            chunks
        ),
        "content_types": dict(
            content_type_counts
        ),
        "average_characters": round(
            average_characters,
            2,
        ),
        "largest_chunk": max(
            character_counts,
            default=0,
        ),
        "smallest_chunk": min(
            character_counts,
            default=0,
        ),
    }
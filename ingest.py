from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
import re
import sys
import unicodedata

from src.chunker import (
    DocumentChunk,
    chunk_text_document,
    summarize_chunks,
)
from src.config import (
    DEFAULT_CONTENT_TYPE,
    DOCUMENTS_DIR,
    create_required_directories,
    validate_configuration,
)
from src.embedding_service import get_embedding_service
from src.vector_store import VectorStoreService


EXPECTED_DOCUMENT_COUNT = 20
MINIMUM_DOCUMENT_CHARACTERS = 500

METADATA_LABELS: dict[str, tuple[str, ...]] = {
    "title": (
        "ចំណងជើង",
        "TITLE",
    ),
    "topic": (
        "ប្រធានបទ",
        "TOPIC",
    ),
    "keywords": (
        "ពាក្យគន្លឹះ",
        "KEYWORDS",
    ),
    "source_description": (
        "ប្រភពមូលដ្ឋាន",
        "ប្រភព",
        "SOURCE",
    ),
    "language": (
        "ភាសា",
        "LANGUAGE",
    ),
}

CONTENT_LABELS = (
    "ខ្លឹមសារ",
    "CONTENT",
)


@dataclass(frozen=True)
class TextDocument:
    """
    Represents one loaded UTF-8 TXT knowledge document.
    """

    document_id: str
    source: str
    source_path: str
    title: str
    topic: str
    keywords: str
    source_description: str
    language: str
    text: str
    character_count: int


def configure_console_encoding() -> None:
    """
    Allow Khmer text to display correctly in Windows
    terminals.
    """
    if hasattr(
        sys.stdout,
        "reconfigure",
    ):
        sys.stdout.reconfigure(
            encoding="utf-8",
            errors="replace",
        )

    if hasattr(
        sys.stderr,
        "reconfigure",
    ):
        sys.stderr.reconfigure(
            encoding="utf-8",
            errors="replace",
        )


def normalize_text(
    text: str,
) -> str:
    """
    Normalize Khmer Unicode and whitespace while
    preserving paragraph boundaries.
    """
    if not isinstance(
        text,
        str,
    ):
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


def normalize_metadata_value(
    value: str,
) -> str:
    """
    Normalize one metadata value into a single line.
    """
    normalized_value = normalize_text(
        value
    )

    normalized_value = re.sub(
        r"\s+",
        " ",
        normalized_value,
    )

    return normalized_value.strip()


def create_preview(
    text: str,
    maximum_length: int = 350,
) -> str:
    """
    Create a short one-line preview for the terminal.
    """
    preview = " | ".join(
        line.strip()
        for line in text.splitlines()
        if line.strip()
    )

    if len(preview) <= maximum_length:
        return preview

    return (
        preview[:maximum_length].rstrip()
        + "..."
    )


def build_label_pattern(
    labels: tuple[str, ...],
) -> re.Pattern[str]:
    """
    Build a pattern that accepts both Khmer and
    English colons.
    """
    ordered_labels = sorted(
        labels,
        key=len,
        reverse=True,
    )

    label_expression = "|".join(
        re.escape(label)
        for label in ordered_labels
    )

    return re.compile(
        rf"^\s*(?:{label_expression})"
        rf"\s*[៖:]\s*(.*?)\s*$",
        flags=re.IGNORECASE,
    )


METADATA_PATTERNS = {
    field_name: build_label_pattern(
        labels
    )
    for field_name, labels
    in METADATA_LABELS.items()
}

CONTENT_PATTERN = build_label_pattern(
    CONTENT_LABELS
)


def match_metadata_line(
    line: str,
) -> tuple[str, str] | None:
    """
    Return the metadata field and value when a line
    contains recognized metadata.
    """
    for field_name, pattern in (
        METADATA_PATTERNS.items()
    ):
        match = pattern.match(
            line
        )

        if match:
            value = normalize_metadata_value(
                match.group(1)
            )

            return (
                field_name,
                value,
            )

    return None


def match_content_marker(
    line: str,
) -> str | None:
    """
    Detect an optional CONTENT or ខ្លឹមសារ marker.

    Return content written on the same line when present.
    """
    match = CONTENT_PATTERN.match(
        line
    )

    if not match:
        return None

    return normalize_text(
        match.group(1)
    )


def remove_duplicate_title(
    text: str,
    title: str,
) -> str:
    """
    Remove a repeated title from the beginning of the
    body when it exactly matches the metadata title.
    """
    normalized_text = normalize_text(
        text
    )

    normalized_title = normalize_metadata_value(
        title
    )

    if (
        not normalized_text
        or not normalized_title
    ):
        return normalized_text

    lines = normalized_text.splitlines()

    first_content_index: int | None = None

    for index, line in enumerate(
        lines
    ):
        if line.strip():
            first_content_index = index
            break

    if first_content_index is None:
        return ""

    first_line = normalize_metadata_value(
        lines[first_content_index]
    )

    if first_line != normalized_title:
        return normalized_text

    del lines[first_content_index]

    return normalize_text(
        "\n".join(
            lines
        )
    )


def create_document_id(
    relative_source_path: str,
    filename_stem: str,
) -> str:
    """
    Create a stable document identifier from the
    relative TXT path.
    """
    normalized_stem = re.sub(
        r"\s+",
        "_",
        filename_stem.strip(),
    )

    normalized_stem = re.sub(
        r"[^\w\u1780-\u17ff-]+",
        "_",
        normalized_stem,
    )

    normalized_stem = normalized_stem.strip(
        "_"
    )

    if not normalized_stem:
        normalized_stem = "document"

    path_hash = sha1(
        relative_source_path.encode(
            "utf-8"
        )
    ).hexdigest()[:8]

    return (
        f"{normalized_stem}-"
        f"{path_hash}"
    )


def list_text_files(
    directory: Path,
) -> list[Path]:
    """
    List all visible TXT documents recursively.
    """
    if not directory.exists():
        return []

    text_files = [
        file_path
        for file_path in directory.rglob(
            "*.txt"
        )
        if file_path.is_file()
        and not file_path.name.startswith(".")
    ]

    return sorted(
        text_files,
        key=lambda file_path: (
            file_path.as_posix().casefold()
        ),
    )


def get_relative_source_path(
    text_file: Path,
) -> str:
    """
    Return a TXT path relative to DOCUMENTS_DIR.
    """
    try:
        return text_file.relative_to(
            DOCUMENTS_DIR
        ).as_posix()

    except ValueError:
        return text_file.name


def parse_text_document(
    text_file: Path,
) -> TextDocument:
    """
    Load one UTF-8 TXT file and separate its metadata
    from its factual content.
    """
    try:
        raw_text = text_file.read_text(
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError as error:
        raise ValueError(
            "The file is not valid UTF-8 text."
        ) from error

    raw_text = normalize_text(
        raw_text
    )

    if not raw_text:
        raise ValueError(
            "The document is empty."
        )

    metadata: dict[str, str] = {
        "title": "",
        "topic": "",
        "keywords": "",
        "source_description": "",
        "language": "km",
    }

    content_lines: list[str] = []
    reading_header = True

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()

        if reading_header:
            if not line:
                continue

            metadata_match = match_metadata_line(
                line
            )

            if metadata_match is not None:
                field_name, value = (
                    metadata_match
                )

                if value:
                    metadata[
                        field_name
                    ] = value

                continue

            content_marker_value = (
                match_content_marker(
                    line
                )
            )

            if content_marker_value is not None:
                reading_header = False

                if content_marker_value:
                    content_lines.append(
                        content_marker_value
                    )

                continue

            reading_header = False

        content_lines.append(
            raw_line
        )

    content = normalize_text(
        "\n".join(
            content_lines
        )
    )

    required_metadata = (
        "title",
        "topic",
        "keywords",
    )

    missing_metadata = [
        field_name
        for field_name in required_metadata
        if not metadata[
            field_name
        ].strip()
    ]

    if missing_metadata:
        raise ValueError(
            "Missing required metadata: "
            + ", ".join(
                missing_metadata
            )
        )

    content = remove_duplicate_title(
        text=content,
        title=metadata["title"],
    )

    if not content:
        raise ValueError(
            "No document content remained after "
            "metadata parsing."
        )

    if (
        len(content)
        < MINIMUM_DOCUMENT_CHARACTERS
    ):
        raise ValueError(
            "Document content is unexpectedly short. "
            f"Found only {len(content)} characters."
        )

    relative_source_path = (
        get_relative_source_path(
            text_file
        )
    )

    document_id = create_document_id(
        relative_source_path=(
            relative_source_path
        ),
        filename_stem=text_file.stem,
    )

    return TextDocument(
        document_id=document_id,
        source=text_file.name,
        source_path=relative_source_path,
        title=metadata["title"],
        topic=metadata["topic"],
        keywords=metadata["keywords"],
        source_description=(
            metadata[
                "source_description"
            ]
        ),
        language=(
            metadata["language"]
            or "km"
        ),
        text=content,
        character_count=len(
            content
        ),
    )


def load_all_text_documents(
    text_files: list[Path],
) -> tuple[
    list[TextDocument],
    list[str],
]:
    """
    Load all TXT documents while collecting clear
    per-file errors.
    """
    documents: list[
        TextDocument
    ] = []

    errors: list[str] = []

    for text_file in text_files:
        try:
            document = parse_text_document(
                text_file
            )

            documents.append(
                document
            )

        except Exception as error:
            relative_path = (
                get_relative_source_path(
                    text_file
                )
            )

            errors.append(
                f"{relative_path}: {error}"
            )

    return (
        documents,
        errors,
    )


def validate_documents(
    documents: list[TextDocument],
) -> None:
    """
    Validate the loaded document collection.
    """
    if not documents:
        raise RuntimeError(
            "No usable TXT documents were loaded."
        )

    document_ids = [
        document.document_id
        for document in documents
    ]

    if (
        len(document_ids)
        != len(set(document_ids))
    ):
        raise RuntimeError(
            "Duplicate document IDs were generated."
        )

    source_paths = [
        document.source_path
        for document in documents
    ]

    if (
        len(source_paths)
        != len(set(source_paths))
    ):
        raise RuntimeError(
            "Duplicate source paths were found."
        )

    empty_documents = [
        document.source_path
        for document in documents
        if not document.text.strip()
    ]

    if empty_documents:
        raise RuntimeError(
            "Some TXT documents contain no usable "
            "content: "
            + ", ".join(
                empty_documents
            )
        )


def create_document_chunks(
    documents: list[TextDocument],
) -> list[DocumentChunk]:
    """
    Create searchable chunks from every TXT document.
    """
    chunks: list[
        DocumentChunk
    ] = []

    for document in documents:
        document_chunks = (
            chunk_text_document(
                document_id=(
                    document.document_id
                ),
                source=document.source,
                source_path=(
                    document.source_path
                ),
                title=document.title,
                topic=document.topic,
                keywords=document.keywords,
                source_description=(
                    document.source_description
                ),
                language=document.language,
                text=document.text,
            )
        )

        if not document_chunks:
            raise RuntimeError(
                "No chunks were created from: "
                f"{document.source_path}"
            )

        chunks.extend(
            document_chunks
        )

    return chunks


def validate_theory_chunks(
    documents: list[TextDocument],
    chunks: list[DocumentChunk],
) -> None:
    """
    Ensure all documents created valid theory chunks.
    """
    if not chunks:
        raise RuntimeError(
            "No searchable chunks were created."
        )

    invalid_types = sorted(
        {
            chunk.content_type
            for chunk in chunks
            if (
                chunk.content_type
                != DEFAULT_CONTENT_TYPE
            )
        }
    )

    if invalid_types:
        raise RuntimeError(
            "Only theory chunks are allowed. "
            "Invalid content types: "
            f"{invalid_types}"
        )

    empty_chunks = [
        chunk.chunk_id
        for chunk in chunks
        if not chunk.text.strip()
    ]

    if empty_chunks:
        raise RuntimeError(
            "One or more generated chunks "
            "contain empty text."
        )

    represented_document_ids = {
        chunk.document_id
        for chunk in chunks
    }

    missing_documents = [
        document.source_path
        for document in documents
        if (
            document.document_id
            not in represented_document_ids
        )
    ]

    if missing_documents:
        raise RuntimeError(
            "Some documents produced no searchable "
            "chunks: "
            + ", ".join(
                missing_documents
            )
        )


def print_document_summary(
    documents: list[TextDocument],
) -> None:
    """
    Print TXT loading statistics.
    """
    character_counts = [
        document.character_count
        for document in documents
    ]

    total_characters = sum(
        character_counts
    )

    average_characters = (
        total_characters
        / len(documents)
        if documents
        else 0
    )

    print("\nDocument loading summary")

    print(
        f"Loaded documents: "
        f"{len(documents)}"
    )

    print(
        f"Total characters: "
        f"{total_characters}"
    )

    print(
        "Average characters per document: "
        f"{average_characters:.2f}"
    )

    print(
        f"Smallest document: "
        f"{min(character_counts, default=0)}"
    )

    print(
        f"Largest document: "
        f"{max(character_counts, default=0)}"
    )


def print_chunking_summary(
    chunks: list[DocumentChunk],
) -> None:
    """
    Print chunk statistics and one sample.
    """
    summary = summarize_chunks(
        chunks
    )

    print("\nChunking summary")

    print(
        f"Documents represented: "
        f"{summary['documents']}"
    )

    print(
        f"Total chunks: "
        f"{summary['total_chunks']}"
    )

    print(
        f"Content types: "
        f"{summary['content_types']}"
    )

    print(
        f"Average characters: "
        f"{summary['average_characters']}"
    )

    print(
        f"Smallest chunk: "
        f"{summary['smallest_chunk']}"
    )

    print(
        f"Largest chunk: "
        f"{summary['largest_chunk']}"
    )

    sample = chunks[0]

    print("\nTXT chunk sample")

    print(
        f"Source: {sample.source}"
    )

    print(
        f"Source path: "
        f"{sample.source_path}"
    )

    print(
        f"Title: {sample.title}"
    )

    print(
        f"Topic: {sample.topic}"
    )

    print(
        f"Chunk index: "
        f"{sample.chunk_index}"
    )

    print(
        f"Chunk ID: "
        f"{sample.chunk_id}"
    )

    print(
        create_preview(
            sample.text
        )
    )


def print_search_test(
    vector_store: VectorStoreService,
) -> None:
    """
    Run one retrieval test after indexing.
    """
    test_query = (
        "តើរដ្ឋបាលសាធារណៈ"
        "មានន័យដូចម្តេច?"
    )

    results = vector_store.query(
        query_text=test_query,
        top_k=3,
        where={
            "content_type": (
                DEFAULT_CONTENT_TYPE
            ),
        },
    )

    print("\nVector search test")

    print(
        f"Question: {test_query}"
    )

    if not results:
        raise RuntimeError(
            "The test search returned no results."
        )

    for result in results:
        source_title = (
            result.title
            or result.source
        )

        print(
            f"{result.rank}. "
            f"{source_title}"
        )

        print(
            "   Relevance score: "
            f"{result.relevance_score:.4f}"
        )

        print(
            f"   Source: "
            f"{result.source}"
        )


def main() -> None:
    """
    Run the complete TXT document-ingestion pipeline.
    """
    configure_console_encoding()

    create_required_directories()

    validate_configuration(
        require_api_key=False
    )

    text_files = list_text_files(
        DOCUMENTS_DIR
    )

    if not text_files:
        print(
            "No TXT documents were found."
        )

        print(
            f"Add UTF-8 TXT files to: "
            f"{DOCUMENTS_DIR}"
        )

        raise SystemExit(1)

    print(
        f"Found {len(text_files)} "
        "TXT document(s)."
    )

    if (
        len(text_files)
        != EXPECTED_DOCUMENT_COUNT
    ):
        raise RuntimeError(
            "The knowledge base must contain exactly "
            f"{EXPECTED_DOCUMENT_COUNT} TXT documents. "
            f"Found {len(text_files)}."
        )

    print(
        "\n1. Loading TXT documents..."
    )

    documents, loading_errors = (
        load_all_text_documents(
            text_files
        )
    )

    if loading_errors:
        print(
            "\nDocument loading errors:"
        )

        for error in loading_errors:
            print(
                f"- {error}"
            )

        raise RuntimeError(
            "One or more TXT documents could not "
            "be loaded."
        )

    validate_documents(
        documents
    )

    print_document_summary(
        documents
    )

    print(
        "\n2. Creating theory chunks..."
    )

    chunks = create_document_chunks(
        documents
    )

    validate_theory_chunks(
        documents=documents,
        chunks=chunks,
    )

    print_chunking_summary(
        chunks
    )

    print(
        "\n3. Loading embedding model..."
    )

    embedding_service = (
        get_embedding_service()
    )

    print(
        f"Embedding model: "
        f"{embedding_service.model_name}"
    )

    print(
        f"Embedding dimension: "
        f"{embedding_service.embedding_dimension}"
    )

    print(
        "\n4. Creating vector database..."
    )

    vector_store = VectorStoreService(
        embedding_service=(
            embedding_service
        )
    )

    stored_count = (
        vector_store.index_chunks(
            chunks=chunks,
            recreate=True,
            show_progress=True,
        )
    )

    if stored_count != len(chunks):
        raise RuntimeError(
            "Stored chunk count does not match "
            "generated chunk count."
        )

    print(
        "\nVector database summary"
    )

    print(
        f"Collection: "
        f"{vector_store.collection_name}"
    )

    print(
        f"Stored chunks: "
        f"{stored_count}"
    )

    print(
        "Storage directory: "
        f"{vector_store.persist_directory}"
    )

    print(
        f"Content type: "
        f"{DEFAULT_CONTENT_TYPE}"
    )

    print(
        "\n5. Testing vector retrieval..."
    )

    print_search_test(
        vector_store
    )

    print(
        "\nIngestion completed successfully."
    )


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print(
            "\nIngestion was cancelled."
        )

        raise SystemExit(1)

    except Exception as error:
        print(
            "\nIngestion failed:"
        )

        print(
            str(error)
        )

        raise SystemExit(1)
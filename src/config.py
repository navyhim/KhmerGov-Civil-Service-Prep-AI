from pathlib import Path
import os

from dotenv import load_dotenv


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = (
    BASE_DIR
    / "data"
    / "documents"
)

VECTOR_STORE_DIR = (
    BASE_DIR
    / "data"
    / "vector_store"
)

EVALUATION_DIR = (
    BASE_DIR
    / "evaluation"
)


# ---------------------------------------------------------
# Knowledge-base configuration
# ---------------------------------------------------------

COLLECTION_NAME = (
    "khmergov_admin_theory"
)

COLLECTION_LANGUAGE = "km"

DEFAULT_CONTENT_TYPE = "theory"

SUPPORTED_DOCUMENT_EXTENSION = ".txt"


# ---------------------------------------------------------
# Embedding configuration
# ---------------------------------------------------------

EMBEDDING_MODEL_NAME = (
    "intfloat/multilingual-e5-small"
)

EMBEDDING_BATCH_SIZE = 32

VECTOR_BATCH_SIZE = 64


# ---------------------------------------------------------
# Chunking configuration
# ---------------------------------------------------------

# Character-based settings for clean Khmer TXT documents.
CHUNK_SIZE = 900

CHUNK_OVERLAP = 120


# ---------------------------------------------------------
# Retrieval configuration
# ---------------------------------------------------------

# Number of final results normally returned by retrieval.
DEFAULT_TOP_K = 7

# Minimum semantic relevance accepted after vector search.
# This value should later be tuned with evaluation questions.
MIN_RELEVANCE_SCORE = 0.45

# Ignore extremely short or unhelpful retrieved chunks.
MIN_RETRIEVAL_CHARACTERS = 100

# Retrieve extra candidates before filtering and reranking.
RETRIEVAL_CANDIDATE_MULTIPLIER = 4

# Maximum amount of retrieved context passed to the LLM.
MAX_CONTEXT_CHARACTERS = 9000


# ---------------------------------------------------------
# Environment variables
# ---------------------------------------------------------

load_dotenv(
    BASE_DIR / ".env",
    override=False,
)

DEEPSEEK_API_KEY = os.getenv(
    "DEEPSEEK_API_KEY",
    "",
).strip()

DEEPSEEK_BASE_URL = os.getenv(
    "DEEPSEEK_BASE_URL",
    "https://api.deepseek.com",
).strip()

DEEPSEEK_MODEL = os.getenv(
    "DEEPSEEK_MODEL",
    "deepseek-v4-flash",
).strip()


# ---------------------------------------------------------
# Directory setup
# ---------------------------------------------------------

def create_required_directories() -> None:
    """
    Create all directories required by the application.
    """
    required_directories = (
        DOCUMENTS_DIR,
        VECTOR_STORE_DIR,
        EVALUATION_DIR,
    )

    for directory in required_directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# ---------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------

def validate_configuration(
    require_api_key: bool = False,
) -> None:
    """
    Validate application configuration before ingestion
    or application startup.
    """
    if not COLLECTION_NAME.strip():
        raise ValueError(
            "COLLECTION_NAME cannot be empty."
        )

    if not COLLECTION_LANGUAGE.strip():
        raise ValueError(
            "COLLECTION_LANGUAGE cannot be empty."
        )

    if not DEFAULT_CONTENT_TYPE.strip():
        raise ValueError(
            "DEFAULT_CONTENT_TYPE cannot be empty."
        )

    if (
        SUPPORTED_DOCUMENT_EXTENSION
        != ".txt"
    ):
        raise ValueError(
            "The knowledge base currently supports "
            "only .txt documents."
        )

    if not EMBEDDING_MODEL_NAME.strip():
        raise ValueError(
            "EMBEDDING_MODEL_NAME cannot be empty."
        )

    if EMBEDDING_BATCH_SIZE < 1:
        raise ValueError(
            "EMBEDDING_BATCH_SIZE must be "
            "at least 1."
        )

    if VECTOR_BATCH_SIZE < 1:
        raise ValueError(
            "VECTOR_BATCH_SIZE must be "
            "at least 1."
        )

    if CHUNK_SIZE < 200:
        raise ValueError(
            "CHUNK_SIZE must be at least "
            "200 characters."
        )

    if CHUNK_OVERLAP < 0:
        raise ValueError(
            "CHUNK_OVERLAP cannot be negative."
        )

    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller "
            "than CHUNK_SIZE."
        )

    if DEFAULT_TOP_K < 1:
        raise ValueError(
            "DEFAULT_TOP_K must be at least 1."
        )

    if not (
        0.0
        <= MIN_RELEVANCE_SCORE
        <= 1.0
    ):
        raise ValueError(
            "MIN_RELEVANCE_SCORE must be "
            "between 0 and 1."
        )

    if MIN_RETRIEVAL_CHARACTERS < 1:
        raise ValueError(
            "MIN_RETRIEVAL_CHARACTERS must be "
            "at least 1."
        )

    if (
        RETRIEVAL_CANDIDATE_MULTIPLIER
        < 1
    ):
        raise ValueError(
            "RETRIEVAL_CANDIDATE_MULTIPLIER "
            "must be at least 1."
        )

    if (
        MAX_CONTEXT_CHARACTERS
        < CHUNK_SIZE
    ):
        raise ValueError(
            "MAX_CONTEXT_CHARACTERS must be "
            "greater than or equal to CHUNK_SIZE."
        )

    if require_api_key:
        if not DEEPSEEK_API_KEY:
            raise ValueError(
                "DEEPSEEK_API_KEY is missing "
                "from the .env file."
            )

        if not DEEPSEEK_BASE_URL:
            raise ValueError(
                "DEEPSEEK_BASE_URL cannot be empty."
            )

        if not DEEPSEEK_MODEL:
            raise ValueError(
                "DEEPSEEK_MODEL cannot be empty."
            )
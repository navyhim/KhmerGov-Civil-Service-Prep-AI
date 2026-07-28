from __future__ import annotations

import re
from typing import Any
import unicodedata

import streamlit as st

from src.config import DEFAULT_TOP_K
from src.conversation_agent import ConversationAgent


SYSTEM_NAME = "KhmerGov Civil Service Prep AI"

INTERNAL_TOP_K = DEFAULT_TOP_K
CITATION_SCORE_GAP = 0.03
MAX_DISPLAYED_CITATIONS = 3

NO_INFORMATION_MESSAGE = (
    "រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់"
    "នៅក្នុងឯកសារដែលបានដាក់បញ្ចូលទេ។"
)

SYSTEM_ERROR_MESSAGE = (
    "ប្រព័ន្ធជួបបញ្ហាបណ្ដោះអាសន្ន"
    "ក្នុងការបង្កើតចម្លើយពេញលេញ។ "
    "សូមសាកល្បងសំណួរនេះម្តងទៀត។"
)

STARTUP_ERROR_MESSAGE = (
    "ប្រព័ន្ធមិនអាចភ្ជាប់ទៅកាន់"
    "មូលដ្ឋានចំណេះដឹងបានទេ។ "
    "សូមពិនិត្យមើលថាបានដំណើរការ "
    "python ingest.py រួចហើយ។"
)

WELCOME_MESSAGE = """
សួស្តី! ខ្ញុំជា KhmerGov Civil Service Prep AI
ជាជំនួយការសិក្សាសម្រាប់ស្វែងយល់អំពីរដ្ឋបាលសាធារណៈ
និងមុខងារសាធារណៈនៅកម្ពុជា។

អ្នកអាចសួរសំណួរអំពីរដ្ឋបាលសាធារណៈ មុខងារសាធារណៈ
មន្ត្រីរាជការ ស្ថាប័នរដ្ឋ អភិបាលកិច្ច គោលនយោបាយសាធារណៈ
សេវាសាធារណៈ ច្បាប់រដ្ឋបាល វិមជ្ឈការ ហិរញ្ញវត្ថុសាធារណៈ
និងប្រធានបទពាក់ព័ន្ធផ្សេងៗ។
""".strip()


st.set_page_config(
    page_title=SYSTEM_NAME,
    page_icon=None,
    layout="wide",
)


@st.cache_resource(
    show_spinner=False,
)
def get_agent() -> ConversationAgent:
    """
    Create and fully initialize one shared agent.
    """
    agent = ConversationAgent()

    agent.retriever.warm_up()

    return agent


def initialize_session_state() -> None:
    """
    Initialize Streamlit conversation state.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "last_topic" not in st.session_state:
        st.session_state.last_topic = ""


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
        return ""

    normalized_text = unicodedata.normalize(
        "NFC",
        text,
    )

    for character in (
        "\u200b",
        "\ufeff",
        "\u00ad",
    ):
        normalized_text = (
            normalized_text.replace(
                character,
                "",
            )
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
        r"\s+",
        " ",
        normalized_text,
    )

    return normalized_text.strip()


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    """
    Convert a value to float without breaking the UI.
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


def safe_int(
    value: Any,
    default: int = 0,
) -> int:
    """
    Convert a value to integer without breaking the UI.
    """
    try:
        return int(
            value
        )

    except (
        TypeError,
        ValueError,
    ):
        return default


def create_preview(
    text: str,
    maximum_length: int = 300,
) -> str:
    """
    Create a short one-line preview of retrieved text.
    """
    preview = " ".join(
        str(
            text
            or ""
        ).split()
    )

    if len(preview) <= maximum_length:
        return preview

    return (
        preview[:maximum_length].rstrip()
        + "..."
    )


def detect_topic(
    question: str,
) -> str:
    """
    Detect an explicitly mentioned public-
    administration study topic.
    """
    normalized_question = (
        normalize_text(
            question
        )
        .casefold()
        .replace(
            " ",
            "",
        )
    )

    topic_patterns = (
        (
            (
                "រដ្ឋបាលសាធារណៈ",
                "ការគ្រប់គ្រងសាធារណៈ",
                "publicadministration",
            ),
            "រដ្ឋបាលសាធារណៈ",
        ),
        (
            (
                "មុខងារសាធារណៈ",
                "មន្ត្រីរាជការ",
                "មន្ត្រីសាធារណៈ",
                "ក្រមសីលធម៌មន្ត្រី",
                "ការជ្រើសរើសមន្ត្រី",
            ),
            "មុខងារសាធារណៈ និងមន្ត្រីរាជការ",
        ),
        (
            (
                "រដ្ឋធម្មនុញ្ញ",
                "អំណាចនីតិបញ្ញត្តិ",
                "អំណាចនីតិប្រតិបត្តិ",
                "អំណាចតុលាការ",
                "ស្ថាប័នរដ្ឋ",
                "រដ្ឋសភា",
                "ព្រឹទ្ធសភា",
                "រាជរដ្ឋាភិបាល",
            ),
            "រដ្ឋធម្មនុញ្ញ និងស្ថាប័នរដ្ឋ",
        ),
        (
            (
                "អភិបាលកិច្ច",
                "អភិបាលកិច្ចល្អ",
                "តម្លាភាព",
                "គណនេយ្យភាព",
                "នីតិរដ្ឋ",
                "ការចូលរួម",
            ),
            "អភិបាលកិច្ចល្អ",
        ),
        (
            (
                "គោលនយោបាយសាធារណៈ",
                "ការរៀបចំគោលនយោបាយ",
                "ការអនុវត្តគោលនយោបាយ",
                "ការវាយតម្លៃគោលនយោបាយ",
            ),
            "គោលនយោបាយសាធារណៈ",
        ),
        (
            (
                "សេវាសាធារណៈ",
                "ការផ្តល់សេវា",
                "ច្រកចេញចូលតែមួយ",
                "ប្រសិទ្ធភាពសេវា",
            ),
            "សេវាសាធារណៈ",
        ),
        (
            (
                "វិមជ្ឈការ",
                "វិសហមជ្ឈការ",
                "រដ្ឋបាលថ្នាក់ក្រោមជាតិ",
                "រដ្ឋបាលឃុំ",
                "រដ្ឋបាលសង្កាត់",
            ),
            "វិមជ្ឈការ និងរដ្ឋបាលថ្នាក់ក្រោមជាតិ",
        ),
        (
            (
                "ច្បាប់រដ្ឋបាល",
                "លិខិតបទដ្ឋានគតិយុត្ត",
                "ព្រះរាជក្រឹត្យ",
                "អនុក្រឹត្យ",
                "ប្រកាស",
                "សេចក្តីសម្រេច",
                "សារាចរ",
            ),
            "ច្បាប់រដ្ឋបាល និងលិខិតបទដ្ឋានគតិយុត្ត",
        ),
        (
            (
                "ហិរញ្ញវត្ថុសាធារណៈ",
                "ថវិកាជាតិ",
                "ចំណូលសាធារណៈ",
                "ចំណាយសាធារណៈ",
                "ពន្ធដារ",
                "លទ្ធកម្មសាធារណៈ",
            ),
            "ហិរញ្ញវត្ថុសាធារណៈ",
        ),
        (
            (
                "អំពើពុករលួយ",
                "ប្រឆាំងអំពើពុករលួយ",
                "សុចរិតភាព",
                "ទំនាស់ផលប្រយោជន៍",
            ),
            "ការប្រឆាំងអំពើពុករលួយ និងសុចរិតភាព",
        ),
    )

    for keywords, topic_name in topic_patterns:
        if any(
            keyword in normalized_question
            for keyword in keywords
        ):
            return topic_name

    return ""


def looks_like_follow_up(
    question: str,
) -> bool:
    """
    Detect a short question that likely depends on
    the previous conversation topic.
    """
    normalized_question = normalize_text(
        question
    )

    follow_up_terms = (
        "មានន័យដូចម្តេច",
        "មានប៉ុន្មាន",
        "មានអ្វីខ្លះ",
        "មានតួនាទីអ្វី",
        "មានភារកិច្ចអ្វី",
        "មានកាតព្វកិច្ចអ្វី",
        "មានសារៈសំខាន់អ្វី",
        "មានគោលបំណងអ្វី",
        "មានគោលការណ៍អ្វីខ្លះ",
        "មានដំណាក់កាលអ្វីខ្លះ",
        "មានជំហានអ្វីខ្លះ",
        "ខុសគ្នាដូចម្តេច",
        "ហេតុអ្វី",
        "យ៉ាងដូចម្តេច",
        "វាជាអ្វី",
        "វា",
        "នោះ",
        "ខាងលើ",
        "បន្ថែមទៀត",
    )

    return (
        len(normalized_question)
        <= 120
        and any(
            term in normalized_question
            for term in follow_up_terms
        )
    )


def prepare_retrieval_question(
    question: str,
) -> tuple[str, str]:
    """
    Prepare a complete retrieval question.

    Return the question sent to the agent and any
    newly detected topic.
    """
    cleaned_question = normalize_text(
        question
    )

    detected_topic = detect_topic(
        cleaned_question
    )

    if detected_topic:
        return (
            cleaned_question,
            detected_topic,
        )

    previous_topic = str(
        st.session_state.get(
            "last_topic",
            "",
        )
    ).strip()

    if (
        previous_topic
        and looks_like_follow_up(
            cleaned_question
        )
    ):
        expanded_question = (
            f"{previous_topic}៖ "
            f"{cleaned_question}"
        )

        return (
            expanded_question,
            "",
        )

    return (
        cleaned_question,
        "",
    )


def serialize_sources(
    sources: list[Any],
) -> list[dict[str, Any]]:
    """
    Convert source objects into values safe for
    Streamlit session state.
    """
    serialized_sources: list[
        dict[str, Any]
    ] = []

    for source in sources:
        metadata = dict(
            getattr(
                source,
                "metadata",
                {},
            )
            or {}
        )

        relevance_score = safe_float(
            getattr(
                source,
                "relevance_score",
                0.0,
            )
        )

        rerank_score = safe_float(
            metadata.get(
                "rerank_score",
                relevance_score,
            ),
            relevance_score,
        )

        serialized_sources.append(
            {
                "chunk_id": str(
                    getattr(
                        source,
                        "chunk_id",
                        "",
                    )
                ).strip(),
                "document_id": str(
                    getattr(
                        source,
                        "document_id",
                        metadata.get(
                            "document_id",
                            "",
                        ),
                    )
                ).strip(),
                "title": str(
                    getattr(
                        source,
                        "title",
                        metadata.get(
                            "title",
                            "",
                        ),
                    )
                ).strip(),
                "topic": str(
                    getattr(
                        source,
                        "topic",
                        metadata.get(
                            "topic",
                            "",
                        ),
                    )
                ).strip(),
                "keywords": str(
                    getattr(
                        source,
                        "keywords",
                        metadata.get(
                            "keywords",
                            "",
                        ),
                    )
                ).strip(),
                "source_description": str(
                    getattr(
                        source,
                        "source_description",
                        metadata.get(
                            "source_description",
                            "",
                        ),
                    )
                ).strip(),
                "source": str(
                    getattr(
                        source,
                        "source",
                        metadata.get(
                            "source",
                            "",
                        ),
                    )
                ).strip(),
                "source_path": str(
                    getattr(
                        source,
                        "source_path",
                        metadata.get(
                            "source_path",
                            "",
                        ),
                    )
                ).strip(),
                "chunk_index": safe_int(
                    getattr(
                        source,
                        "chunk_index",
                        metadata.get(
                            "chunk_index",
                            0,
                        ),
                    )
                ),
                "content_type": str(
                    getattr(
                        source,
                        "content_type",
                        metadata.get(
                            "content_type",
                            "theory",
                        ),
                    )
                ).strip(),
                "text": str(
                    getattr(
                        source,
                        "text",
                        "",
                    )
                ),
                "relevance_score": (
                    relevance_score
                ),
                "rerank_score": (
                    rerank_score
                ),
            }
        )

    return serialized_sources


def source_identity(
    source: dict[str, Any],
) -> str:
    """
    Return a stable identity used to remove duplicate
    document citations.
    """
    return (
        str(
            source.get(
                "document_id",
                "",
            )
        ).strip()
        or str(
            source.get(
                "source_path",
                "",
            )
        ).strip()
        or str(
            source.get(
                "source",
                "",
            )
        ).strip()
        or str(
            source.get(
                "title",
                "",
            )
        ).strip()
        or str(
            source.get(
                "chunk_id",
                "",
            )
        ).strip()
    )


def source_score(
    source: dict[str, Any],
) -> float:
    """
    Return the best available score for one source.
    """
    return safe_float(
        source.get(
            "rerank_score",
            source.get(
                "relevance_score",
                0.0,
            ),
        )
    )


def select_document_citations(
    sources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Select the strongest unique TXT document citations.
    """
    valid_sources = [
        source
        for source in sources
        if source_identity(
            source
        )
    ]

    if not valid_sources:
        return []

    ranked_sources = sorted(
        valid_sources,
        key=source_score,
        reverse=True,
    )

    best_score = source_score(
        ranked_sources[0]
    )

    minimum_score = (
        best_score
        - CITATION_SCORE_GAP
    )

    citations: list[
        dict[str, Any]
    ] = []

    seen_documents: set[str] = set()

    for source in ranked_sources:
        if (
            source_score(
                source
            )
            < minimum_score
        ):
            continue

        identity = source_identity(
            source
        )

        if identity in seen_documents:
            continue

        seen_documents.add(
            identity
        )

        citations.append(
            source
        )

        if (
            len(citations)
            >= MAX_DISPLAYED_CITATIONS
        ):
            break

    return citations


def display_source_information(
    sources: list[dict[str, Any]],
    show_technical_details: bool,
) -> None:
    """
    Display supporting TXT document information.
    """
    if not sources:
        return

    citations = select_document_citations(
        sources
    )

    if not citations:
        return

    st.markdown(
        "**ប្រភពឯកសារពាក់ព័ន្ធ៖**"
    )

    for citation in citations:
        title = str(
            citation.get(
                "title",
                "",
            )
        ).strip()

        source_name = str(
            citation.get(
                "source",
                "",
            )
        ).strip()

        display_name = (
            title
            or source_name
            or "ឯកសារមិនមានចំណងជើង"
        )

        st.markdown(
            f"- **{display_name}**"
        )

        if (
            source_name
            and source_name != display_name
        ):
            st.caption(
                f"ឯកសារ៖ {source_name}"
            )

    if not show_technical_details:
        return

    with st.expander(
        "ព័ត៌មានបច្ចេកទេសអំពីការស្វែងរក"
    ):
        for index, source in enumerate(
            sources,
            start=1,
        ):
            st.markdown(
                f"**លទ្ធផលស្វែងរកទី{index}**"
            )

            title = str(
                source.get(
                    "title",
                    "",
                )
            ).strip()

            topic = str(
                source.get(
                    "topic",
                    "",
                )
            ).strip()

            source_name = str(
                source.get(
                    "source",
                    "",
                )
            ).strip()

            source_path = str(
                source.get(
                    "source_path",
                    "",
                )
            ).strip()

            chunk_index = safe_int(
                source.get(
                    "chunk_index",
                    0,
                )
            )

            relevance_score = safe_float(
                source.get(
                    "relevance_score",
                    0.0,
                )
            )

            rerank_score = safe_float(
                source.get(
                    "rerank_score",
                    relevance_score,
                ),
                relevance_score,
            )

            if title:
                st.write(
                    f"ចំណងជើង៖ {title}"
                )

            if topic:
                st.write(
                    f"ប្រធានបទ៖ {topic}"
                )

            if source_name:
                st.write(
                    f"ឯកសារ៖ {source_name}"
                )

            if (
                source_path
                and source_path != source_name
            ):
                st.write(
                    f"ទីតាំងឯកសារ៖ {source_path}"
                )

            if chunk_index > 0:
                st.write(
                    f"កំណាត់អត្ថបទទី៖ "
                    f"{chunk_index}"
                )

            st.write(
                "ប្រភេទ៖ ខ្លឹមសារទ្រឹស្តី"
            )

            st.write(
                "ពិន្ទុភាពពាក់ព័ន្ធ៖ "
                f"{relevance_score:.4f}"
            )

            st.write(
                "ពិន្ទុរៀបចំឡើងវិញ៖ "
                f"{rerank_score:.4f}"
            )

            preview = create_preview(
                str(
                    source.get(
                        "text",
                        "",
                    )
                )
            )

            if preview:
                st.caption(
                    preview
                )

            if index < len(sources):
                st.divider()


def display_chat_history(
    show_technical_details: bool,
) -> None:
    """
    Display stored user and assistant messages.
    """
    for message in (
        st.session_state.messages
    ):
        role = message.get(
            "role",
            "assistant",
        )

        with st.chat_message(
            role
        ):
            st.markdown(
                message.get(
                    "content",
                    "",
                )
            )

            if role == "assistant":
                display_source_information(
                    sources=message.get(
                        "sources",
                        [],
                    ),
                    show_technical_details=(
                        show_technical_details
                    ),
                )


def clear_conversation() -> None:
    """
    Remove conversation messages and previous topic.
    """
    st.session_state.messages = []
    st.session_state.last_topic = ""


def load_application_agent() -> (
    ConversationAgent | None
):
    """
    Load the application agent and display an error
    when the knowledge collection is unavailable.
    """
    try:
        with st.spinner(
            "កំពុងរៀបចំប្រព័ន្ធស្វែងរកឯកសារ..."
        ):
            return get_agent()

    except Exception as error:
        print(
            "Application startup failed: "
            f"{type(error).__name__}: {error}"
        )

        st.error(
            STARTUP_ERROR_MESSAGE
        )

        return None


def update_last_topic(
    detected_topic: str,
    serialized_sources: list[
        dict[str, Any]
    ],
) -> None:
    """
    Update follow-up context using the detected topic
    or the topic of the strongest retrieved source.
    """
    if detected_topic:
        st.session_state.last_topic = (
            detected_topic
        )

        return

    for source in serialized_sources:
        source_topic = str(
            source.get(
                "topic",
                "",
            )
        ).strip()

        if source_topic:
            st.session_state.last_topic = (
                source_topic
            )

            return


def process_user_question(
    agent: ConversationAgent,
    cleaned_question: str,
    show_technical_details: bool,
) -> None:
    """
    Retrieve evidence, generate an answer, and store
    the completed conversation turn.
    """
    (
        retrieval_question,
        detected_topic,
    ) = prepare_retrieval_question(
        cleaned_question
    )

    with st.chat_message(
        "assistant"
    ):
        with st.spinner(
            "កំពុងស្វែងរកព័ត៌មាន និងរៀបចំចម្លើយ..."
        ):
            try:
                result = agent.answer_question(
                    question=retrieval_question,
                    top_k=INTERNAL_TOP_K,
                )

                has_grounded_answer = (
                    result.retrieval_succeeded
                    and result.generation_succeeded
                    and bool(
                        result.sources
                    )
                )

                if (
                    result.retrieval_succeeded
                    and result.generation_succeeded
                ):
                    displayed_answer = (
                        result.answer.strip()
                    )

                    serialized_sources = (
                        serialize_sources(
                            result.sources
                        )
                    )

                    update_last_topic(
                        detected_topic=(
                            detected_topic
                        ),
                        serialized_sources=(
                            serialized_sources
                        ),
                    )

                elif result.error:
                    displayed_answer = (
                        SYSTEM_ERROR_MESSAGE
                    )

                    serialized_sources = []

                    print(
                        "Answer generation failed: "
                        f"{result.error}"
                    )

                elif not result.retrieval_succeeded:
                    displayed_answer = (
                        NO_INFORMATION_MESSAGE
                    )

                    serialized_sources = []

                else:
                    displayed_answer = (
                        SYSTEM_ERROR_MESSAGE
                    )

                    serialized_sources = []

                st.markdown(
                    displayed_answer
                )
                display_source_information(
                    sources=serialized_sources,
                    show_technical_details=(
                        show_technical_details
                    ),
                )

                assistant_message: dict[
                    str,
                    Any,
                ] = {
                    "role": "assistant",
                    "content": displayed_answer,
                    "sources": (
                        serialized_sources
                    ),
                }

                if result.error:
                    assistant_message[
                        "error"
                    ] = result.error

                    print(
                        "Answer generation warning: "
                        f"{result.error}"
                    )

                st.session_state.messages.append(
                    assistant_message
                )

            except Exception as error:
                import traceback

                traceback.print_exc()

                print(
                    "Question processing failed: "
                    f"{type(error).__name__}: "
                    f"{error}"
                )

                st.error(
                    SYSTEM_ERROR_MESSAGE
                )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": (
                            SYSTEM_ERROR_MESSAGE
                        ),
                        "sources": [],
                        "error": (
                            f"{type(error).__name__}: "
                            f"{error}"
                        ),
                    }
                )


def display_sidebar() -> bool:
    """
    Display settings and available document topics.

    Return whether technical retrieval details should
    be displayed.
    """
    with st.sidebar:
        st.header(
            "ការកំណត់"
        )

        show_technical_details = st.checkbox(
            label=(
                "បង្ហាញព័ត៌មានបច្ចេកទេស"
            ),
            value=False,
            help=(
                "បង្ហាញខ្លឹមសារដែលបានស្វែងរក "
                "និងពិន្ទុភាពពាក់ព័ន្ធ។"
            ),
        )

        st.divider()

        st.markdown(
            "**ប្រធានបទសំខាន់ៗក្នុងឯកសារ**"
        )

        available_topics = (
            "រដ្ឋបាលសាធារណៈ",
            "មុខងារសាធារណៈ និងមន្ត្រីរាជការ",
            "រដ្ឋធម្មនុញ្ញ និងស្ថាប័នរដ្ឋ",
            "អភិបាលកិច្ចល្អ",
            "គោលនយោបាយសាធារណៈ",
            "សេវាសាធារណៈ",
            "ច្បាប់រដ្ឋបាល",
            "វិមជ្ឈការ និងរដ្ឋបាលថ្នាក់ក្រោមជាតិ",
            "ហិរញ្ញវត្ថុសាធារណៈ",
            "ការប្រឆាំងអំពើពុករលួយ",
        )

        for topic in available_topics:
            st.write(
                topic
            )

        if st.session_state.messages:
            st.divider()

            if st.button(
                "សម្អាតការសន្ទនា",
                use_container_width=True,
            ):
                clear_conversation()
                st.rerun()

    return show_technical_details


def main() -> None:
    """
    Run the KhmerGov Civil Service Prep AI Streamlit app.
    """
    initialize_session_state()

    st.title(
        SYSTEM_NAME
    )

    st.caption(
        "ជំនួយការសិក្សាភាសាខ្មែរសម្រាប់"
        "ស្វែងយល់អំពីរដ្ឋបាលសាធារណៈ"
        "និងមុខងារសាធារណៈនៅកម្ពុជា"
    )

    show_technical_details = (
        display_sidebar()
    )

    agent = load_application_agent()

    if agent is None:
        return

    if not st.session_state.messages:
        with st.chat_message(
            "assistant"
        ):
            st.markdown(
                WELCOME_MESSAGE
            )

    display_chat_history(
        show_technical_details=(
            show_technical_details
        )
    )

    user_question = st.chat_input(
        "សរសេរសំណួររបស់អ្នកនៅទីនេះ..."
    )

    if user_question is None:
        return

    cleaned_question = normalize_text(
        user_question
    )

    if not cleaned_question:
        return

    st.session_state.messages.append(
        {
            "role": "user",
            "content": cleaned_question,
        }
    )

    with st.chat_message(
        "user"
    ):
        st.markdown(
            cleaned_question
        )

    process_user_question(
        agent=agent,
        cleaned_question=(
            cleaned_question
        ),
        show_technical_details=(
            show_technical_details
        ),
    )


if __name__ == "__main__":
    main()
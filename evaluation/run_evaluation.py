from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )

load_dotenv(
    PROJECT_ROOT / ".env"
)

from src.conversation_agent import (  # noqa: E402
    ConversationAgent,
    NO_INFORMATION_MESSAGE,
)


DEFAULT_QUERIES_FILE = (
    EVALUATION_DIR / "test_queries.json"
)

DEFAULT_JSON_OUTPUT = (
    EVALUATION_DIR / "evaluation_results.json"
)

DEFAULT_MARKDOWN_OUTPUT = (
    EVALUATION_DIR / "evaluation_results.md"
)


def parse_arguments() -> argparse.Namespace:
    """
    Read command-line options.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run LearnWithMe Gov evaluation queries "
            "and save the results."
        )
    )

    parser.add_argument(
        "--queries",
        type=Path,
        default=DEFAULT_QUERIES_FILE,
        help=(
            "Path to the JSON file containing "
            "evaluation queries."
        ),
    )

    parser.add_argument(
        "--json-output",
        type=Path,
        default=DEFAULT_JSON_OUTPUT,
        help="Path for the generated JSON results.",
    )

    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_MARKDOWN_OUTPUT,
        help=(
            "Path for the generated Markdown "
            "evaluation report."
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help=(
            "Optional retrieval top_k value. "
            "When omitted, the project default is used."
        ),
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help=(
            "Delay in seconds between queries "
            "to reduce API rate-limit problems."
        ),
    )

    return parser.parse_args()


def load_test_queries(
    path: Path,
) -> list[dict[str, Any]]:
    """
    Load and validate evaluation queries.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Query file was not found: {path}"
        )

    try:
        raw_data = json.loads(
            path.read_text(
                encoding="utf-8",
            )
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path}: {error}"
        ) from error

    if not isinstance(
        raw_data,
        list,
    ):
        raise ValueError(
            "The test query file must contain "
            "a JSON list."
        )

    if not raw_data:
        raise ValueError(
            "The test query list is empty."
        )

    validated_queries: list[
        dict[str, Any]
    ] = []

    for index, item in enumerate(
        raw_data,
        start=1,
    ):
        if not isinstance(
            item,
            dict,
        ):
            raise ValueError(
                f"Query item {index} must be "
                "a JSON object."
            )

        question = str(
            item.get(
                "question",
                "",
            )
        ).strip()

        if not question:
            raise ValueError(
                f"Query item {index} has no question."
            )

        validated_queries.append(
            {
                "id": item.get(
                    "id",
                    index,
                ),
                "type": str(
                    item.get(
                        "type",
                        "unspecified",
                    )
                ).strip(),
                "question": question,
                "expected_behavior": str(
                    item.get(
                        "expected_behavior",
                        "",
                    )
                ).strip(),
                "expected_out_of_scope": bool(
                    item.get(
                        "expected_out_of_scope",
                        False,
                    )
                ),
            }
        )

    return validated_queries


def normalize_text(
    value: object,
) -> str:
    """
    Normalize text for safe comparison.
    """
    if not isinstance(
        value,
        str,
    ):
        return ""

    return "".join(
        value.split()
    ).strip()


def contains_no_information_message(
    answer: str,
) -> bool:
    """
    Detect the strict no-information response.
    """
    compact_answer = normalize_text(
        answer
    )

    markers = (
        NO_INFORMATION_MESSAGE,
        "រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់",
        "មិនមានព័ត៌មានគ្រប់គ្រាន់",
        "មិនអាចឆ្លើយបានដោយផ្អែកលើឯកសារ",
        "ឯកសារមិនមានព័ត៌មានគ្រប់គ្រាន់",
    )

    return any(
        normalize_text(
            marker
        )
        in compact_answer
        for marker in markers
    )


def safe_float(
    value: object,
    default: float = 0.0,
) -> float:
    """
    Convert an unknown value safely to float.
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


def serialize_source(
    source: object,
) -> dict[str, Any]:
    """
    Convert a retrieved source into JSON-safe data.
    """
    metadata = getattr(
        source,
        "metadata",
        {},
    )

    if not isinstance(
        metadata,
        dict,
    ):
        metadata = {}

    title = str(
        getattr(
            source,
            "title",
            "",
        )
        or metadata.get(
            "title",
            "",
        )
    ).strip()

    source_name = str(
        getattr(
            source,
            "source",
            "",
        )
        or metadata.get(
            "source",
            "",
        )
    ).strip()

    source_path = str(
        getattr(
            source,
            "source_path",
            "",
        )
        or metadata.get(
            "source_path",
            "",
        )
    ).strip()

    document_id = str(
        getattr(
            source,
            "document_id",
            "",
        )
        or metadata.get(
            "document_id",
            "",
        )
    ).strip()

    chunk_id = str(
        getattr(
            source,
            "chunk_id",
            "",
        )
        or metadata.get(
            "chunk_id",
            "",
        )
    ).strip()

    relevance_score = safe_float(
        getattr(
            source,
            "relevance_score",
            metadata.get(
                "relevance_score",
                0.0,
            ),
        )
    )

    return {
        "title": title,
        "source": source_name,
        "source_path": source_path,
        "document_id": document_id,
        "chunk_id": chunk_id,
        "relevance_score": round(
            relevance_score,
            4,
        ),
    }


def evaluate_behavior(
    *,
    expected_out_of_scope: bool,
    answer: str,
    sources: list[dict[str, Any]],
    retrieval_succeeded: bool,
    generation_succeeded: bool,
    error: str,
) -> tuple[bool, str]:
    """
    Perform automatic behavior checks.

    This verifies system behavior but does not fully
    verify factual correctness. In-scope answers still
    require manual review.
    """
    has_answer = bool(
        answer.strip()
    )

    has_sources = bool(
        sources
    )

    has_no_information = (
        contains_no_information_message(
            answer
        )
    )

    has_error = bool(
        error.strip()
    )

    if expected_out_of_scope:
        checks = {
            "returned_no_information": (
                has_no_information
            ),
            "showed_no_sources": (
                not has_sources
            ),
            "had_no_system_error": (
                not has_error
            ),
        }

        passed = all(
            checks.values()
        )

        failed_checks = [
            name
            for name, status
            in checks.items()
            if not status
        ]

        if passed:
            return (
                True,
                (
                    "Returned the safe no-information "
                    "response without unrelated sources."
                ),
            )

        return (
            False,
            "Failed checks: "
            + ", ".join(
                failed_checks
            ),
        )

    checks = {
        "returned_answer": (
            has_answer
            and not has_no_information
        ),
        "retrieval_succeeded": (
            retrieval_succeeded
        ),
        "generation_succeeded": (
            generation_succeeded
        ),
        "showed_sources": (
            has_sources
        ),
        "had_no_system_error": (
            not has_error
        ),
    }

    passed = all(
        checks.values()
    )

    failed_checks = [
        name
        for name, status
        in checks.items()
        if not status
    ]

    if passed:
        return (
            True,
            (
                "The system returned an answer with "
                "supporting sources. Manual correctness "
                "review is still required."
            ),
        )

    return (
        False,
        "Failed checks: "
        + ", ".join(
            failed_checks
        ),
    )


def run_single_query(
    *,
    agent: ConversationAgent,
    test_case: dict[str, Any],
    top_k: int | None,
) -> dict[str, Any]:
    """
    Run one evaluation query and record its result.
    """
    question = test_case[
        "question"
    ]

    start_time = time.perf_counter()

    try:
        if top_k is None:
            result = agent.answer_question(
                question=question,
            )

        else:
            result = agent.answer_question(
                question=question,
                top_k=top_k,
            )

        elapsed_seconds = (
            time.perf_counter()
            - start_time
        )

        answer = str(
            result.answer
            or ""
        ).strip()

        error = str(
            result.error
            or ""
        ).strip()

        serialized_sources = [
            serialize_source(
                source
            )
            for source
            in result.sources
        ]

        automatic_pass, reason = (
            evaluate_behavior(
                expected_out_of_scope=(
                    test_case[
                        "expected_out_of_scope"
                    ]
                ),
                answer=answer,
                sources=serialized_sources,
                retrieval_succeeded=bool(
                    result.retrieval_succeeded
                ),
                generation_succeeded=bool(
                    result.generation_succeeded
                ),
                error=error,
            )
        )

        return {
            "id": test_case[
                "id"
            ],
            "type": test_case[
                "type"
            ],
            "question": question,
            "expected_behavior": test_case[
                "expected_behavior"
            ],
            "expected_out_of_scope": test_case[
                "expected_out_of_scope"
            ],
            "answer": answer,
            "sources": serialized_sources,
            "source_count": len(
                serialized_sources
            ),
            "retrieval_succeeded": bool(
                result.retrieval_succeeded
            ),
            "generation_succeeded": bool(
                result.generation_succeeded
            ),
            "best_relevance_score": round(
                safe_float(
                    result.best_relevance_score
                ),
                4,
            ),
            "error": error,
            "response_time_seconds": round(
                elapsed_seconds,
                2,
            ),
            "automatic_pass": (
                automatic_pass
            ),
            "automatic_reason": reason,
            "manual_correctness": (
                "Not reviewed"
            ),
            "manual_groundedness": (
                "Not reviewed"
            ),
            "manual_khmer_clarity": (
                "Not reviewed"
            ),
        }

    except Exception as error:
        elapsed_seconds = (
            time.perf_counter()
            - start_time
        )

        return {
            "id": test_case[
                "id"
            ],
            "type": test_case[
                "type"
            ],
            "question": question,
            "expected_behavior": test_case[
                "expected_behavior"
            ],
            "expected_out_of_scope": test_case[
                "expected_out_of_scope"
            ],
            "answer": "",
            "sources": [],
            "source_count": 0,
            "retrieval_succeeded": False,
            "generation_succeeded": False,
            "best_relevance_score": 0.0,
            "error": (
                f"{type(error).__name__}: "
                f"{error}"
            ),
            "response_time_seconds": round(
                elapsed_seconds,
                2,
            ),
            "automatic_pass": False,
            "automatic_reason": (
                "The evaluation query caused "
                "an exception."
            ),
            "manual_correctness": (
                "Not reviewed"
            ),
            "manual_groundedness": (
                "Not reviewed"
            ),
            "manual_khmer_clarity": (
                "Not reviewed"
            ),
        }


def create_summary(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Create an automatic evaluation summary.
    """
    total = len(
        results
    )

    passed = sum(
        1
        for result
        in results
        if result[
            "automatic_pass"
        ]
    )

    failed = (
        total - passed
    )

    pass_rate = (
        (passed / total) * 100
        if total
        else 0.0
    )

    response_times = [
        safe_float(
            result.get(
                "response_time_seconds",
                0.0,
            )
        )
        for result
        in results
    ]

    average_response_time = (
        sum(
            response_times
        )
        / len(
            response_times
        )
        if response_times
        else 0.0
    )

    in_scope_results = [
        result
        for result
        in results
        if not result[
            "expected_out_of_scope"
        ]
    ]

    out_of_scope_results = [
        result
        for result
        in results
        if result[
            "expected_out_of_scope"
        ]
    ]

    return {
        "total_queries": total,
        "automatic_passed": passed,
        "automatic_failed": failed,
        "automatic_pass_rate": round(
            pass_rate,
            2,
        ),
        "average_response_time_seconds": round(
            average_response_time,
            2,
        ),
        "in_scope_queries": len(
            in_scope_results
        ),
        "out_of_scope_queries": len(
            out_of_scope_results
        ),
        "manual_review_note": (
            "Automatic checks verify system behavior. "
            "Answer correctness, groundedness, and Khmer "
            "clarity must be reviewed manually."
        ),
    }


def write_json_results(
    *,
    output_path: Path,
    summary: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    """
    Save full evaluation results as UTF-8 JSON.
    """
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "project": "LearnWithMe Gov",
        "evaluation_time": (
            datetime.now()
            .astimezone()
            .isoformat(
                timespec="seconds"
            )
        ),
        "summary": summary,
        "results": results,
    }

    output_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def escape_markdown_cell(
    value: object,
) -> str:
    """
    Escape text before placing it in a Markdown table.
    """
    text = str(
        value
        if value is not None
        else ""
    )

    text = text.replace(
        "|",
        "\\|",
    )

    text = text.replace(
        "\n",
        "<br>",
    )

    return text.strip()


def build_source_text(
    sources: list[dict[str, Any]],
) -> str:
    """
    Build readable source text for Markdown output.
    """
    if not sources:
        return "None"

    source_labels: list[str] = []

    for source in sources:
        label = (
            source.get(
                "title",
                "",
            )
            or source.get(
                "source",
                "",
            )
            or source.get(
                "document_id",
                "",
            )
            or "Unknown source"
        )

        score = safe_float(
            source.get(
                "relevance_score",
                0.0,
            )
        )

        source_labels.append(
            f"{label} ({score:.4f})"
        )

    return "<br>".join(
        source_labels
    )


def write_markdown_results(
    *,
    output_path: Path,
    summary: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    """
    Save a readable Markdown evaluation report.
    """
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    lines = [
        "# LearnWithMe Gov Evaluation Results",
        "",
        "## Evaluation Summary",
        "",
        (
            f"- Total queries: "
            f"{summary['total_queries']}"
        ),
        (
            f"- Automatically passed: "
            f"{summary['automatic_passed']}"
        ),
        (
            f"- Automatically failed: "
            f"{summary['automatic_failed']}"
        ),
        (
            f"- Automatic pass rate: "
            f"{summary['automatic_pass_rate']}%"
        ),
        (
            f"- Average response time: "
            f"{summary['average_response_time_seconds']} "
            f"seconds"
        ),
        "",
        (
            "> Automatic checks verify retrieval, "
            "generation, source display, and graceful "
            "failure behavior. Correctness, groundedness, "
            "and Khmer clarity still require manual review."
        ),
        "",
        "## Test Results",
        "",
        (
            "| No. | Type | Question | Sources | "
            "Score | Auto Status | Manual Review |"
        ),
        (
            "|---:|---|---|---|---:|---|---|"
        ),
    ]

    for result in results:
        status = (
            "Pass"
            if result[
                "automatic_pass"
            ]
            else "Fail"
        )

        sources_text = build_source_text(
            result[
                "sources"
            ]
        )

        lines.append(
            "| "
            + " | ".join(
                [
                    escape_markdown_cell(
                        result[
                            "id"
                        ]
                    ),
                    escape_markdown_cell(
                        result[
                            "type"
                        ]
                    ),
                    escape_markdown_cell(
                        result[
                            "question"
                        ]
                    ),
                    escape_markdown_cell(
                        sources_text
                    ),
                    escape_markdown_cell(
                        result[
                            "best_relevance_score"
                        ]
                    ),
                    escape_markdown_cell(
                        status
                    ),
                    "Not reviewed",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Detailed Responses",
            "",
        ]
    )

    for result in results:
        lines.extend(
            [
                (
                    f"### Query {result['id']}: "
                    f"{result['type']}"
                ),
                "",
                "**Question**",
                "",
                result[
                    "question"
                ],
                "",
                "**Expected behavior**",
                "",
                (
                    result[
                        "expected_behavior"
                    ]
                    or "Not specified"
                ),
                "",
                "**Generated answer**",
                "",
                (
                    result[
                        "answer"
                    ]
                    or "No answer generated."
                ),
                "",
                "**Automatic result**",
                "",
                (
                    "Pass"
                    if result[
                        "automatic_pass"
                    ]
                    else "Fail"
                ),
                "",
                "**Reason**",
                "",
                result[
                    "automatic_reason"
                ],
                "",
                "**Sources**",
                "",
                build_source_text(
                    result[
                        "sources"
                    ]
                ),
                "",
                "**Manual review**",
                "",
                "- Correctness: Not reviewed",
                "- Groundedness: Not reviewed",
                "- Khmer clarity: Not reviewed",
                "",
                "---",
                "",
            ]
        )

    output_path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


def print_console_result(
    *,
    current: int,
    total: int,
    result: dict[str, Any],
) -> None:
    """
    Print one concise result to the terminal.
    """
    status = (
        "PASS"
        if result[
            "automatic_pass"
        ]
        else "FAIL"
    )

    print(
        f"\n[{current}/{total}] "
        f"{status}"
    )

    print(
        f"Type: {result['type']}"
    )

    print(
        f"Question: {result['question']}"
    )

    print(
        "Best score: "
        f"{result['best_relevance_score']}"
    )

    print(
        "Sources: "
        f"{result['source_count']}"
    )

    print(
        "Time: "
        f"{result['response_time_seconds']}s"
    )

    if result[
        "error"
    ]:
        print(
            f"Error: {result['error']}"
        )

    print(
        "Reason: "
        f"{result['automatic_reason']}"
    )


def main() -> None:
    """
    Run the complete evaluation.
    """
    arguments = parse_arguments()

    queries_path = (
        arguments.queries.resolve()
    )

    json_output_path = (
        arguments.json_output.resolve()
    )

    markdown_output_path = (
        arguments.markdown_output.resolve()
    )

    print(
        "LearnWithMe Gov Evaluation"
    )

    print(
        f"Loading queries from: {queries_path}"
    )

    test_queries = load_test_queries(
        queries_path
    )

    print(
        f"Loaded {len(test_queries)} queries."
    )

    print(
        "Initializing the RAG agent..."
    )

    agent = ConversationAgent()

    print(
        "Agent initialized successfully."
    )

    results: list[
        dict[str, Any]
    ] = []

    total_queries = len(
        test_queries
    )

    for index, test_case in enumerate(
        test_queries,
        start=1,
    ):
        print(
            "\nRunning query "
            f"{index}/{total_queries}..."
        )

        result = run_single_query(
            agent=agent,
            test_case=test_case,
            top_k=arguments.top_k,
        )

        results.append(
            result
        )

        print_console_result(
            current=index,
            total=total_queries,
            result=result,
        )

        if (
            index < total_queries
            and arguments.delay > 0
        ):
            time.sleep(
                arguments.delay
            )

    summary = create_summary(
        results
    )

    write_json_results(
        output_path=json_output_path,
        summary=summary,
        results=results,
    )

    write_markdown_results(
        output_path=markdown_output_path,
        summary=summary,
        results=results,
    )

    print(
        "\nEvaluation completed."
    )

    print(
        "Automatic pass rate: "
        f"{summary['automatic_pass_rate']}%"
    )

    print(
        f"JSON results: {json_output_path}"
    )

    print(
        "Markdown results: "
        f"{markdown_output_path}"
    )

    print(
        "\nReview the generated answers manually "
        "before writing the final evaluation conclusion."
    )


if __name__ == "__main__":
    main()
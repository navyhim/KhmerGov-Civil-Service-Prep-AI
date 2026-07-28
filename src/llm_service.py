from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)

from src.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
)
from src.prompts import (
    KHMER_ANSWER_SYSTEM_PROMPT,
    build_grounded_answer_prompt,
)


GENERATION_ERROR_MESSAGE = (
    "ប្រព័ន្ធមិនអាចបង្កើតចម្លើយបាននៅពេលនេះទេ។ "
    "សូមព្យាយាមម្តងទៀត។"
)

NO_INFORMATION_MESSAGE = (
    "រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់"
    "នៅក្នុងឯកសារដែលបានដាក់បញ្ចូលទេ។"
)

DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 2
REPAIR_TEMPERATURE = 0.1

SENTENCE_ENDINGS = (
    "។",
    "?",
    "!",
    "៕",
)

LIST_ITEM_PATTERN = re.compile(
    r"^\s*(?:"
    r"[០-៩0-9]+[\.\)]"
    r"|[-•]"
    r"|[កខគឃងចជឈញដឋឌឍណតថទធនបផពភមយរលវសហឡអ]"
    r"[\.\)]"
    r")\s*\S+"
)

MARKDOWN_HEADING_PATTERN = re.compile(
    r"^\s*#{1,6}\s*",
)

MARKDOWN_BOLD_PATTERN = re.compile(
    r"\*\*(.*?)\*\*",
)

NO_INFORMATION_MARKERS = (
    NO_INFORMATION_MESSAGE,
    "រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់",
    "មិនមានព័ត៌មានគ្រប់គ្រាន់",
    "មិនអាចរកឃើញចម្លើយ",
    "ឯកសារមិនមានព័ត៌មានគ្រប់គ្រាន់",
    "មិនអាចឆ្លើយបានដោយផ្អែកលើឯកសារ",
    "បរិបទមិនមានព័ត៌មានគ្រប់គ្រាន់",
    "ព័ត៌មានដែលបានផ្តល់មិនគ្រប់គ្រាន់",
)


@dataclass(frozen=True)
class LLMResponse:
    """
    Represents one response returned by the
    DeepSeek language model.
    """

    content: str
    model: str
    success: bool
    error: str = ""


class LLMService:
    """
    Generate clear Khmer answers using only evidence
    retrieved from the indexed TXT knowledge documents.
    """

    def __init__(
        self,
        api_key: str = DEEPSEEK_API_KEY,
        base_url: str = DEEPSEEK_BASE_URL,
        model: str = DEEPSEEK_MODEL,
        temperature: float = 0.1,
        max_tokens: int = 1400,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        if not isinstance(
            api_key,
            str,
        ):
            raise TypeError(
                "The API key must be a string."
            )

        if not isinstance(
            base_url,
            str,
        ):
            raise TypeError(
                "The LLM base URL must be a string."
            )

        if not isinstance(
            model,
            str,
        ):
            raise TypeError(
                "The LLM model name must be a string."
            )

        self.api_key = api_key.strip()
        self.base_url = base_url.strip()
        self.model = model.strip()

        self.temperature = float(
            temperature
        )

        self.max_tokens = int(
            max_tokens
        )

        self.timeout_seconds = float(
            timeout_seconds
        )

        self.max_retries = int(
            max_retries
        )

        if not self.base_url:
            raise ValueError(
                "The LLM base URL cannot be empty."
            )

        if not self.model:
            raise ValueError(
                "The LLM model name cannot be empty."
            )

        if not (
            0.0
            <= self.temperature
            <= 2.0
        ):
            raise ValueError(
                "temperature must be between 0 and 2."
            )

        if self.max_tokens < 100:
            raise ValueError(
                "max_tokens must be at least 100."
            )

        if self.timeout_seconds <= 0:
            raise ValueError(
                "timeout_seconds must be greater than zero."
            )

        if self.max_retries < 0:
            raise ValueError(
                "max_retries cannot be negative."
            )

        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        """
        Create the API client only when it is first needed.
        """
        if self._client is None:
            if not self.api_key:
                raise ValueError(
                    "DEEPSEEK_API_KEY is missing "
                    "from the .env file."
                )

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                max_retries=self.max_retries,
            )

        return self._client

    @staticmethod
    def _normalize_input_text(
        text: str,
    ) -> str:
        """
        Normalize Khmer Unicode and whitespace before
        sending text to the language model.
        """
        if not isinstance(
            text,
            str,
        ):
            raise TypeError(
                "The LLM input must be a string."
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

    @staticmethod
    def _remove_code_fence(
        text: str,
    ) -> str:
        """
        Remove a Markdown code fence surrounding an answer.
        """
        cleaned_text = text.strip()

        if not cleaned_text.startswith(
            "```"
        ):
            return cleaned_text

        lines = cleaned_text.splitlines()

        if (
            lines
            and lines[0].strip().startswith(
                "```"
            )
        ):
            lines = lines[1:]

        if (
            lines
            and lines[-1].strip() == "```"
        ):
            lines = lines[:-1]

        return "\n".join(
            lines
        ).strip()

    @classmethod
    def _clean_generated_text(
        cls,
        text: str,
    ) -> str:
        """
        Remove code fences, unnecessary answer labels,
        and excessive Markdown formatting.
        """
        if not isinstance(
            text,
            str,
        ):
            return ""

        cleaned_text = unicodedata.normalize(
            "NFC",
            text,
        ).strip()

        cleaned_text = cls._remove_code_fence(
            cleaned_text
        )

        prefixes_to_remove = (
            "ចម្លើយ៖",
            "ចម្លើយ:",
            "Answer:",
            "Answer：",
        )

        for prefix in prefixes_to_remove:
            if cleaned_text.startswith(
                prefix
            ):
                cleaned_text = cleaned_text[
                    len(prefix):
                ].strip()

                break

        cleaned_lines: list[str] = []

        for line in cleaned_text.splitlines():
            cleaned_line = (
                MARKDOWN_HEADING_PATTERN.sub(
                    "",
                    line,
                )
            )

            cleaned_line = (
                MARKDOWN_BOLD_PATTERN.sub(
                    r"\1",
                    cleaned_line,
                )
            )

            cleaned_lines.append(
                cleaned_line.rstrip()
            )

        return "\n".join(
            cleaned_lines
        ).strip()

    @staticmethod
    def _normalize_display_text(
        text: str,
    ) -> str:
        """
        Improve spacing and paragraph formatting for
        displayed Khmer answers.
        """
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
            r"(ថ្ងៃទី|ឆ្នាំ)\s+(?=[០-៩0-9])",
            r"\1",
            normalized_text,
        )

        normalized_text = re.sub(
            r"ខែ\s+(?=[\u1780-\u17ff])",
            "ខែ",
            normalized_text,
        )

        normalized_text = re.sub(
            r"[ \t]{2,}",
            " ",
            normalized_text,
        )

        normalized_text = re.sub(
            r"\n[ \t]+",
            "\n",
            normalized_text,
        )

        normalized_text = re.sub(
            r"\n{3,}",
            "\n\n",
            normalized_text,
        )

        return normalized_text.strip()

    @staticmethod
    def _has_complete_list(
        text: str,
    ) -> bool:
        """
        Check whether the answer contains a usable
        numbered or bulleted list.
        """
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        list_items = [
            line
            for line in lines
            if LIST_ITEM_PATTERN.match(
                line
            )
        ]

        if len(list_items) < 2:
            return False

        return all(
            len(item) >= 4
            for item in list_items
        )

    @staticmethod
    def _is_no_information_answer(
        text: str,
    ) -> bool:
        """
        Detect a response stating that the indexed
        documents contain insufficient information.
        """
        normalized_text = unicodedata.normalize(
            "NFC",
            text,
        )

        compact_text = "".join(
            normalized_text.split()
        )

        return any(
            "".join(
                marker.split()
            )
            in compact_text
            for marker
            in NO_INFORMATION_MARKERS
        )

    @classmethod
    def _looks_complete(
        cls,
        text: str,
    ) -> bool:
        """
        Determine whether a generated answer appears
        complete and usable.
        """
        cleaned_text = text.strip()

        if not cleaned_text:
            return False

        if cls._is_no_information_answer(
            cleaned_text
        ):
            return True

        if cls._has_complete_list(
            cleaned_text
        ):
            return True

        if cleaned_text.endswith(
            SENTENCE_ENDINGS
        ):
            return True

        lines = [
            line.strip()
            for line in cleaned_text.splitlines()
            if line.strip()
        ]

        if not lines:
            return False

        final_line = lines[-1]

        if final_line.endswith(
            SENTENCE_ENDINGS
        ):
            return True

        return False

    @classmethod
    def _extract_safe_answer(
        cls,
        text: str,
    ) -> str:
        """
        Extract the longest complete portion of an
        unfinished generated response.
        """
        cleaned_text = text.strip()

        if not cleaned_text:
            return ""

        if cls._is_no_information_answer(
            cleaned_text
        ):
            return NO_INFORMATION_MESSAGE

        if cls._has_complete_list(
            cleaned_text
        ):
            return cleaned_text

        explanation_labels = (
            "ការពន្យល់ខ្លី៖",
            "ការពន្យល់៖",
            "សេចក្តីពន្យល់៖",
        )

        for label in explanation_labels:
            if label not in cleaned_text:
                continue

            direct_answer = cleaned_text.split(
                label,
                maxsplit=1,
            )[0].strip()

            if cls._looks_complete(
                direct_answer
            ):
                return direct_answer

        lines = [
            line.strip()
            for line in cleaned_text.splitlines()
            if line.strip()
        ]

        longest_complete_answer = ""
        accumulated_lines: list[str] = []

        for line in lines:
            accumulated_lines.append(
                line
            )

            candidate = "\n".join(
                accumulated_lines
            ).strip()

            if cls._looks_complete(
                candidate
            ):
                longest_complete_answer = (
                    candidate
                )

        return longest_complete_answer

    def _request_completion(
        self,
        messages: list[
            dict[str, str]
        ],
        temperature: float,
    ) -> tuple[str, str]:
        """
        Send one completion request and return the generated
        text together with its finish reason.
        """
        response = (
            self.client
            .chat
            .completions
            .create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=self.max_tokens,
            )
        )

        if not response.choices:
            return (
                "",
                "",
            )

        choice = response.choices[0]

        content = (
            choice.message.content
            or ""
        )

        finish_reason = (
            choice.finish_reason
            or ""
        )

        return (
            content,
            str(
                finish_reason
            ),
        )

    def _repair_incomplete_answer(
        self,
        user_prompt: str,
        incomplete_answer: str,
    ) -> str:
        """
        Ask the model once to rewrite an incomplete answer
        using the same grounded context.
        """
        repair_prompt = """
ចម្លើយមុនមិនទាន់ពេញលេញ។ សូមសរសេរចម្លើយឡើងវិញឱ្យបានពេញលេញ។

លក្ខខណ្ឌ៖
- ឆ្លើយតែជាភាសាខ្មែរ។
- ប្រើតែព័ត៌មានដែលមានក្នុងបរិបទ។
- ឆ្លើយដោយផ្ទាល់ ច្បាស់លាស់ និងងាយសិក្សា។
- សំណួរដែលសួរអំពីចំនួន ប្រភេទ ជំហាន តួនាទី ឬកាតព្វកិច្ច អាចប្រើបញ្ជីលេខរៀង។
- សំណួរខ្លីអាចឆ្លើយជាប្រយោគពេញលេញមួយ។
- កុំបន្ថែមព័ត៌មានពីចំណេះដឹងខាងក្រៅ។
- កុំបង្កើតឈ្មោះ កាលបរិច្ឆេទ ចំនួន ច្បាប់ ឬស្ថាប័នដែលមិនមានក្នុងបរិបទ។
- កុំសរសេរឈ្មោះប្រភព ឈ្មោះឯកសារ ឬលេខទំព័រក្នុងចម្លើយ។
- កុំប្រើ Markdown code block។
- បើបរិបទមិនមានព័ត៌មានគ្រប់គ្រាន់ ត្រូវឆ្លើយតែ៖
  រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់នៅក្នុងឯកសារដែលបានដាក់បញ្ចូលទេ។
""".strip()

        repair_messages = [
            {
                "role": "system",
                "content": (
                    KHMER_ANSWER_SYSTEM_PROMPT
                ),
            },
            {
                "role": "user",
                "content": user_prompt,
            },
            {
                "role": "assistant",
                "content": incomplete_answer,
            },
            {
                "role": "user",
                "content": repair_prompt,
            },
        ]

        repaired_content, _ = (
            self._request_completion(
                messages=repair_messages,
                temperature=(
                    REPAIR_TEMPERATURE
                ),
            )
        )

        return self._clean_generated_text(
            repaired_content
        )

    def generate_grounded_answer(
        self,
        question: str,
        context: str,
    ) -> LLMResponse:
        """
        Generate a Khmer answer using only retrieved
        public-administration TXT evidence.
        """
        cleaned_question = (
            self._normalize_input_text(
                question
            )
        )

        cleaned_context = (
            self._normalize_input_text(
                context
            )
        )

        if not cleaned_question:
            raise ValueError(
                "The question cannot be empty."
            )

        if not cleaned_context:
            raise ValueError(
                "The retrieved context cannot be empty."
            )

        user_prompt = (
            build_grounded_answer_prompt(
                question=cleaned_question,
                context=cleaned_context,
            )
        )

        messages = [
            {
                "role": "system",
                "content": (
                    KHMER_ANSWER_SYSTEM_PROMPT
                ),
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        try:
            generated_content, finish_reason = (
                self._request_completion(
                    messages=messages,
                    temperature=self.temperature,
                )
            )

            generated_content = (
                self._clean_generated_text(
                    generated_content
                )
            )

            if not generated_content:
                return LLMResponse(
                    content=GENERATION_ERROR_MESSAGE,
                    model=self.model,
                    success=False,
                    error=(
                        "The model returned empty content."
                    ),
                )

            needs_repair = (
                finish_reason.casefold()
                == "length"
                or not self._looks_complete(
                    generated_content
                )
            )

            if (
                needs_repair
                and not self._is_no_information_answer(
                    generated_content
                )
            ):
                repaired_content = (
                    self._repair_incomplete_answer(
                        user_prompt=user_prompt,
                        incomplete_answer=(
                            generated_content
                        ),
                    )
                )

                if repaired_content:
                    generated_content = (
                        repaired_content
                    )

            generated_content = (
                self._normalize_display_text(
                    generated_content
                )
            )

            if not generated_content:
                return LLMResponse(
                    content=GENERATION_ERROR_MESSAGE,
                    model=self.model,
                    success=False,
                    error=(
                        "Generated content was empty "
                        "after normalization."
                    ),
                )

            if not self._looks_complete(
                generated_content
            ):
                return LLMResponse(
                    content=GENERATION_ERROR_MESSAGE,
                    model=self.model,
                    success=False,
                    error=(
                        "The generated answer remained "
                        "incomplete after one repair."
                    ),
                )

            return LLMResponse(
                content=generated_content,
                model=self.model,
                success=True,
                error="",
            )

        except (
            APIConnectionError,
            APITimeoutError,
            APIStatusError,
        ) as error:
            return LLMResponse(
                content=GENERATION_ERROR_MESSAGE,
                model=self.model,
                success=False,
                error=str(
                    error
                ),
            )

        except Exception as error:
            return LLMResponse(
                content=GENERATION_ERROR_MESSAGE,
                model=self.model,
                success=False,
                error=str(
                    error
                ),
            )
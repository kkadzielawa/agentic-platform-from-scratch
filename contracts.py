from dataclasses import dataclass, field
from typing import Literal, Protocol


Role = Literal[
    "system",
    "user",
    "assistant",
    "tool"
]


@dataclass
class ToolCall:

    id: str
    name: str
    arguments_json: str


@dataclass
class ToolSpec:

    name: str
    description: str
    parameters: dict


@dataclass
class Message:

    role: Role
    content: str | None = None

    tool_calls: list[ToolCall] = field(
        default_factory=list
    )

    tool_call_id: str | None = None


@dataclass
class Usage:

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass
class ModelResponse:

    message: Message
    finish_reason: str

    model: str | None = None

    usage: Usage = field(
        default_factory=Usage
    )


class ModelProvider(Protocol):

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec]
    ) -> ModelResponse:
        ...


class ModelProviderError(RuntimeError):
    """An inference provider failed."""
    pass


class TransientModelError(ModelProviderError):
    """A potentially temporary failure."""
    pass


class PermanentModelError(ModelProviderError):
    """A failure that should not be retried."""
    pass



@dataclass
class InferenceAttempt:

    provider_name: str
    attempt: int
    latency_ms: float
    status: str
    usage: Usage | None = None
    error: str | None = None
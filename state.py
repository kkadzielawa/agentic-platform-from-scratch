from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4

from contracts import Message


class RunPhase(str, Enum):
    INFERENCE = "inference"
    TOOL_EXECUTION = "tool_execution"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class RunState:
    session_id: str
    run_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    phase: RunPhase = RunPhase.INFERENCE

    model_calls: int = 0
    tool_calls: int = 0

    messages: list[Message] = field(
        default_factory=list
    )

    error: str | None = None

    @property
    def is_terminal(self) -> bool:
        return self.phase in {
            RunPhase.COMPLETED,
            RunPhase.FAILED,
        }


@dataclass
class SessionState:
    session_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    history: list[Message] = field(
        default_factory=list
    )

    active_run_id: str | None = None

    def begin_turn(self, user_text: str) -> RunState:

        if self.active_run_id is not None:
            raise RuntimeError(
                "Session already has an active run"
            )

        run = RunState(
            session_id=self.session_id
        )

        run.messages.append(
            Message(
                role="user",
                content=user_text,
                tool_calls=[],
                tool_call_id=None,
            )
        )

        self.active_run_id = run.run_id

        return run

    def assert_active(self, run: RunState) -> None:

        if (
            run.session_id != self.session_id
            or run.run_id != self.active_run_id
            or run.is_terminal
        ):
            raise RuntimeError(
                "Run does not belong to the active session"
            )

    def commit(self, run: RunState) -> None:

        self.assert_active(run)

        if run.phase != RunPhase.INFERENCE:
            raise RuntimeError(
                "Cannot commit outside inference phase"
            )

        if (
            not run.messages
            or run.messages[-1].role != "assistant"
            or run.messages[-1].tool_calls
        ):
            raise RuntimeError(
                "Run has no final assistant response"
            )

        self.history.extend(run.messages)

        run.phase = RunPhase.COMPLETED
        self.active_run_id = None

    def fail(
        self,
        run: RunState,
        error: str,
    ) -> None:

        self.assert_active(run)

        run.error = error
        run.phase = RunPhase.FAILED

        self.active_run_id = None
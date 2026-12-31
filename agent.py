
import json

from contracts import Message, ModelProvider
from tool_registry import ToolRegistry

from state import (
    RunPhase,
    RunState,
    SessionState,
)


class Agent:

    def __init__(
        self,
        model: ModelProvider,
        registry: ToolRegistry,
        max_model_calls: int = 6,
        max_tool_calls: int = 12
    ):
        self.model = model
        self.registry = registry
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls

    def execute_turn(
        self,
        session: SessionState,
        run: RunState,
        system_messages: list[Message]
    ) -> Message:

        session.assert_active(run)

        try:

            while True:

                # 1. Enforce the inference budget.

                if run.model_calls >= self.max_model_calls:
                    raise RuntimeError(
                        "Model call budget exhausted"
                    )

                run.phase = RunPhase.INFERENCE

                # 2. Construct model context.

                context = (
                    system_messages
                    + session.history
                    + run.messages
                )

                # 3. Invoke the model.

                run.model_calls += 1

                print(
                    f"\n[AGENT STEP "
                    f"{run.model_calls}/"
                    f"{self.max_model_calls}]"
                )

                response = self.model.generate(
                    messages=context,
                    tools=self.registry.schemas()
                )

                print(f"[MODEL] {response.model}")
                print(f"[USAGE] {response.usage}")

                # 4. Validate the model response.

                if response.finish_reason == "length":
                    raise RuntimeError(
                        "Model output truncated"
                    )

                if response.finish_reason == "other":
                    raise RuntimeError(
                        "Unexpected model termination"
                    )

                assistant_message = response.message

                if assistant_message.role != "assistant":
                    raise RuntimeError(
                        "Invalid model response role"
                    )

                run.messages.append(assistant_message)

                tool_calls = (
                    assistant_message.tool_calls or []
                )

                # 5. Check for successful completion.

                if not tool_calls:

                    if response.finish_reason == "tool_calls":
                        raise RuntimeError(
                            "Expected tool calls but received none"
                        )

                    if not assistant_message.content:
                        raise RuntimeError(
                            "Model returned no answer"
                        )

                    session.commit(run)

                    return assistant_message

                # 6. Enforce execution budgets.

                if run.model_calls >= self.max_model_calls:
                    raise RuntimeError(
                        "Inference budget exhausted"
                    )

                if (
                    run.tool_calls + len(tool_calls)
                    > self.max_tool_calls
                ):
                    raise RuntimeError(
                        "Tool call budget exhausted"
                    )

                # 7. Transition to tool execution.

                run.phase = RunPhase.TOOL_EXECUTION

                for call in tool_calls:

                    print(
                        f"[TOOL CALL] "
                        f"{call.name}: {call.arguments_json}"
                    )

                    run.tool_calls += 1

                    result = self.registry.execute(
                        call.name,
                        call.arguments_json
                    )

                    print(f"[TOOL RESULT] {result}")

                    # 8. Record the tool observation.

                    run.messages.append(
                        Message(
                            role="tool",
                            tool_call_id=call.id,
                            content=json.dumps(result)
                        )
                    )

                # 9. Transition back to inference.

                run.phase = RunPhase.INFERENCE

        except Exception as exc:

            session.fail(
                run,
                str(exc)
            )

            raise

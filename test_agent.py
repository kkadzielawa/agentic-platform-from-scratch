
# test_agent.py

import json
import unittest

from agent import Agent
from contracts import (
    Message,
    ToolCall,
    ToolSpec,
    ModelResponse
)
from tool_registry import ToolRegistry
from bookstore import GET_PRICE_TOOL, get_price


class FakeModelProvider:

    def __init__(self, responses: list[ModelResponse]):
        self.responses = iter(responses)
        self.requests = []

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec]
    ) -> ModelResponse:

        self.requests.append(messages.copy())

        return next(self.responses)


class TestAgent(unittest.TestCase):

    def setUp(self):

        self.registry = ToolRegistry()

        self.registry.register(
            GET_PRICE_TOOL,
            get_price
        )

    def test_direct_answer(self):

        model = FakeModelProvider([
            ModelResponse(
                message=Message(
                    role="assistant",
                    content="Paris."
                ),
                finish_reason="stop"
            )
        ])

        agent = Agent(model, self.registry)

        messages = [
            Message(
                role="user",
                content="What is the capital of France?"
            )
        ]

        answer = agent.run(messages)

        self.assertEqual(answer, "Paris.")
        self.assertEqual(len(model.requests), 1)

    def test_tool_execution(self):

        model = FakeModelProvider([

            # Simulated first inference response.
            ModelResponse(
                message=Message(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="call_001",
                            name="get_price",
                            arguments_json=(
                                '{"title":"calculus"}'
                            )
                        )
                    ]
                ),
                finish_reason="tool_calls"
            ),

            # Simulated second inference response.
            ModelResponse(
                message=Message(
                    role="assistant",
                    content="Calculus costs $40."
                ),
                finish_reason="stop"
            )
        ])

        agent = Agent(model, self.registry)

        messages = [
            Message(
                role="user",
                content="How much does Calculus cost?"
            )
        ]

        answer = agent.run(messages)

        self.assertEqual(
            answer,
            "Calculus costs $40."
        )

        self.assertEqual(len(model.requests), 2)

        # Inspect what was sent to the model
        # during its second invocation.
        second_request = model.requests[1]

        tool_message = second_request[-1]

        self.assertEqual(tool_message.role, "tool")

        self.assertEqual(
            tool_message.tool_call_id,
            "call_001"
        )

        result = json.loads(tool_message.content)

        self.assertEqual(result["price"], 40)

    def test_inference_budget(self):

        model = FakeModelProvider([
            ModelResponse(
                message=Message(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="call_001",
                            name="get_price",
                            arguments_json=(
                                '{"title":"calculus"}'
                            )
                        )
                    ]
                ),
                finish_reason="tool_calls"
            )
        ])

        agent = Agent(
            model=model,
            registry=self.registry,
            max_model_calls=1
        )

        messages = [
            Message(
                role="user",
                content="How much does Calculus cost?"
            )
        ]

        with self.assertRaisesRegex(
            RuntimeError,
            "Inference budget exhausted"
        ):
            agent.run(messages)


if __name__ == "__main__":
    unittest.main()

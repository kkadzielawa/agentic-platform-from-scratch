
# test_gateway.py

import unittest

from contracts import (
    Message,
    ModelResponse,
    ModelProviderError,
    TransientModelError,
    PermanentModelError
)

from model_registry import ModelRegistry
from model_gateway import ModelGateway


class ScriptedProvider:

    def __init__(self, outcomes):

        self.outcomes = iter(outcomes)
        self.calls = 0

    def generate(self, messages, tools):

        self.calls += 1

        outcome = next(self.outcomes)

        if isinstance(outcome, Exception):
            raise outcome

        return outcome


def successful_response():

    return ModelResponse(
        message=Message(
            role="assistant",
            content="Success."
        ),
        finish_reason="stop"
    )


class TestGateway(unittest.TestCase):

    def setUp(self):

        self.messages = [
            Message(
                role="user",
                content="Test question"
            )
        ]

    def make_gateway(
        self,
        primary,
        fallback,
        max_retries=1
    ):

        registry = ModelRegistry()

        registry.register("primary", primary)
        registry.register("fallback", fallback)

        return ModelGateway(
            registry=registry,
            route=("primary", "fallback"),
            max_retries=max_retries,
            base_delay=0
        )

    def test_primary_success(self):

        primary = ScriptedProvider([
            successful_response()
        ])

        fallback = ScriptedProvider([])

        gateway = self.make_gateway(
            primary, fallback
        )

        result = gateway.generate(
            self.messages, []
        )

        self.assertEqual(
            result.message.content,
            "Success."
        )

        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(len(gateway.attempts), 1)

    def test_retry(self):

        primary = ScriptedProvider([
            TransientModelError("Timeout"),
            successful_response()
        ])

        fallback = ScriptedProvider([])

        gateway = self.make_gateway(
            primary, fallback
        )

        gateway.generate(self.messages, [])

        self.assertEqual(primary.calls, 2)
        self.assertEqual(fallback.calls, 0)

        self.assertEqual(
            [a.status for a in gateway.attempts],
            ["transient_error", "success"]
        )

    def test_fallback(self):

        primary = ScriptedProvider([
            TransientModelError("Timeout"),
            TransientModelError("Timeout")
        ])

        fallback = ScriptedProvider([
            successful_response()
        ])

        gateway = self.make_gateway(
            primary, fallback
        )

        result = gateway.generate(
            self.messages, []
        )

        self.assertEqual(primary.calls, 2)
        self.assertEqual(fallback.calls, 1)

        self.assertEqual(
            result.message.content,
            "Success."
        )

        self.assertEqual(
            [a.provider_name for a in gateway.attempts],
            ["primary", "primary", "fallback"]
        )

    def test_permanent_error(self):

        primary = ScriptedProvider([
            PermanentModelError("Unauthorized")
        ])

        fallback = ScriptedProvider([])

        gateway = self.make_gateway(
            primary, fallback
        )

        with self.assertRaises(PermanentModelError):

            gateway.generate(self.messages, [])

        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 0)

    def test_all_providers_fail(self):

        primary = ScriptedProvider([
            TransientModelError("Timeout")
        ])

        fallback = ScriptedProvider([
            TransientModelError("Unavailable")
        ])

        gateway = self.make_gateway(
            primary,
            fallback,
            max_retries=0
        )

        with self.assertRaisesRegex(
            ModelProviderError,
            "All configured providers failed"
        ):

            gateway.generate(self.messages, [])

        self.assertEqual(len(gateway.attempts), 2)


if __name__ == "__main__":
    unittest.main()

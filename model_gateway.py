import time

from contracts import (
    Message,
    ToolSpec,
    ModelResponse,
    ModelProviderError,
    TransientModelError,
    InferenceAttempt
)

from model_registry import ModelRegistry


class ModelGateway:

    def __init__(
        self,
        registry: ModelRegistry,
        route: tuple[str, ...],
        max_retries: int = 1,
        base_delay: float = 0.5,
        max_delay: float = 8.0
    ):

        if not route:
            raise ValueError("Route cannot be empty")

        if max_retries < 0:
            raise ValueError(
                "max_retries cannot be negative"
            )

        if base_delay < 0 or max_delay < 0:
            raise ValueError(
                "Retry delays cannot be negative"
            )

        # Validate configured provider names.
        for name in route:
            registry.get(name)

        self.registry = registry
        self.route = route

        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay

        self.attempts: list[InferenceAttempt] = []

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec]
    ) -> ModelResponse:

        last_error = None

        # OUTER LOOP: model selection and fallback.
        for provider_name in self.route:

            provider = self.registry.get(
                provider_name
            )

            # INNER LOOP: retries against this provider.
            for retry in range(self.max_retries + 1):

                attempt = retry + 1

                started = time.perf_counter()

                try:

                    response = provider.generate(
                        messages=messages,
                        tools=tools
                    )

                except TransientModelError as error:

                    last_error = error

                    self._record_attempt(
                        provider_name,
                        attempt,
                        started,
                        status="transient_error",
                        error=type(error).__name__
                    )

                    if retry < self.max_retries:

                        delay = min(
                            self.max_delay,
                            self.base_delay * 2 ** retry
                        )

                        print(
                            f"[GATEWAY] Retrying "
                            f"{provider_name} in {delay}s"
                        )

                        time.sleep(delay)

                    else:
                        print(
                            f"[GATEWAY] Exhausted retries "
                            f"for {provider_name}"
                        )

                    continue

                except Exception as error:

                    # Permanent failures and unexpected
                    # programming errors are not retried.
                    self._record_attempt(
                        provider_name,
                        attempt,
                        started,
                        status="failed",
                        error=type(error).__name__
                    )

                    raise

                else:

                    self._record_attempt(
                        provider_name,
                        attempt,
                        started,
                        status="success",
                        usage=response.usage
                    )

                    return response

            # Move to the next provider in the route.

        raise ModelProviderError(
            "All configured providers failed"
        ) from last_error

    def _record_attempt(
        self,
        provider_name,
        attempt,
        started,
        status,
        usage=None,
        error=None
    ):

        latency_ms = (
            time.perf_counter() - started
        ) * 1000

        event = InferenceAttempt(
            provider_name=provider_name,
            attempt=attempt,
            latency_ms=latency_ms,
            status=status,
            usage=usage,
            error=error
        )

        self.attempts.append(event)

        print(
            f"[GATEWAY] {provider_name} "
            f"attempt={attempt} "
            f"status={status} "
            f"latency={latency_ms:.1f}ms"
        )


# model_registry.py

from contracts import ModelProvider


class ModelRegistry:

    def __init__(self):

        self._providers: dict[
            str, ModelProvider
        ] = {}

    def register(
        self,
        name: str,
        provider: ModelProvider
    ):

        if name in self._providers:
            raise ValueError(
                f"Model already registered: {name}"
            )

        self._providers[name] = provider

    def get(self, name: str) -> ModelProvider:

        if name not in self._providers:
            raise ValueError(
                f"Unknown model: {name}"
            )

        return self._providers[name]

    def list_models(self) -> list[str]:

        return list(self._providers)

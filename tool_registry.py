import json
from collections.abc import Callable
from contracts import ToolSpec

class ToolRegistry:

    def __init__(self):
        self._tools = {}

    def register(self, spec: ToolSpec, handler: Callable):

        name = spec.name

        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")

        self._tools[name] = {
            "spec": spec,
            "handler": handler
        }


    def schemas(self) -> list[ToolSpec]:

        return [
            tool["spec"]
            for tool in self._tools.values()
        ]

    def execute(self, name: str, arguments_json: str) -> dict:

        # 1. Resolve the requested tool.
        tool = self._tools.get(name)

        if tool is None:
            return {"error": f"Unknown tool: {name}"}

        # 2. Deserialize the arguments.
        try:
            arguments = json.loads(arguments_json)
        except (ValueError, TypeError):
            return {"error": "Invalid JSON arguments"}

        # 3. Validate the arguments.
        error = self._validate(
            arguments,
            tool["spec"].parameters
        )

        if error:
            return {"error": error}

        # 4. Execute the registered function.
        handler = tool["handler"]

        return handler(**arguments)

    def _validate(self, arguments, schema):

        if not isinstance(arguments, dict):
            return "Arguments must be a JSON object"

        properties = schema.get("properties", {})
        required = schema.get("required", [])

        for name in required:
            if name not in arguments:
                return f"Missing required argument: {name}"

        for name, value in arguments.items():

            if name not in properties:
                return f"Unexpected argument: {name}"

            expected_type = properties[name].get("type")

            if expected_type != "string":
                return f"Unsupported schema type: {expected_type}"

            if not isinstance(value, str):
                return f"Argument '{name}' must be a string"

        return None

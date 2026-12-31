import json
import urllib.request

from contracts import (
    Message,
    ToolCall,
    ToolSpec,
    Usage,
    ModelResponse
)

import urllib.error

from contracts import (
    TransientModelError,
    PermanentModelError
)

class OpenAICompatibleProvider:

    def __init__(
        self,
        model: str,
        url: str,
        temperature: float = 0.0,
        timeout: int = 120,
        debug: bool = False
    ):
        self.model = model
        self.url = url
        self.temperature = temperature
        self.timeout = timeout
        self.debug = debug

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec]
    ) -> ModelResponse:

        payload = {
            "model": self.model,
            "messages": [
                self._encode_message(m)
                for m in messages
            ],
            "temperature": self.temperature,
            "stream": False
        }

        if tools:
            payload["tools"] = [
                self._encode_tool(t)
                for t in tools
            ]

        raw_response = self._send_request(payload)

        return self._decode_response(raw_response)

    def _encode_message(self, message: Message) -> dict:

        result = {
            "role": message.role,
            "content": message.content
        }

        if message.tool_calls:

            result["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments_json
                    }
                }
                for call in message.tool_calls
            ]

        if message.tool_call_id is not None:
            result["tool_call_id"] = message.tool_call_id

        return result

    def _encode_tool(self, tool: ToolSpec) -> dict:

        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }
        }

    
    def _send_request(self, payload: dict) -> dict:

        if self.debug:
            print("\n=== LLM REQUEST ===")
            print(json.dumps(payload, indent=2))

        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        try:

            with urllib.request.urlopen(
                request,
                timeout=self.timeout
            ) as response:

                result = json.loads(response.read())

        except urllib.error.HTTPError as error:

            if error.code in {
                408, 429, 500, 502, 503, 504
            }:
                raise TransientModelError(
                    f"HTTP {error.code}"
                ) from error

            raise PermanentModelError(
                f"HTTP {error.code}"
            ) from error

        except urllib.error.URLError as error:

            if isinstance(
                error.reason,
                (TimeoutError, ConnectionError)
            ):
                raise TransientModelError(
                    str(error.reason)
                ) from error

            raise PermanentModelError(
                str(error.reason)
            ) from error

        except (TimeoutError, ConnectionError) as error:

            raise TransientModelError(
                str(error)
            ) from error

        except (ValueError, UnicodeError) as error:

            raise PermanentModelError(
                "Invalid response from inference server"
            ) from error

        if self.debug:
            print("\n=== LLM RESPONSE ===")
            print(json.dumps(result, indent=2))

        return result


    def _decode_response(self, response: dict) -> ModelResponse:

        choice = response["choices"][0]
        raw_message = choice["message"]

        tool_calls = []

        for call in raw_message.get("tool_calls") or []:

            arguments = call["function"]["arguments"]

            if not isinstance(arguments, str):
                arguments = json.dumps(arguments)

            tool_calls.append(
                ToolCall(
                    id=call["id"],
                    name=call["function"]["name"],
                    arguments_json=arguments
                )
            )

        message = Message(
            role="assistant",
            content=raw_message.get("content"),
            tool_calls=tool_calls
        )

        raw_usage = response.get("usage") or {}

        usage = Usage(
            input_tokens=raw_usage.get("prompt_tokens"),
            output_tokens=raw_usage.get("completion_tokens"),
            total_tokens=raw_usage.get("total_tokens")
        )

        finish_reason = choice.get("finish_reason")

        if finish_reason not in {
            "stop", "tool_calls", "length"
        }:
            finish_reason = "other"

        return ModelResponse(
            message=message,
            finish_reason=finish_reason,
            model=response.get("model", self.model),
            usage=usage
        )

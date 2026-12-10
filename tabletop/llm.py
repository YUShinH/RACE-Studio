"""JSON-constrained calls to a local llama.cpp HTTP server."""

from dataclasses import dataclass
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .sim import MAX_ACTIONS


PLAN_SCHEMA = {
    "type": "object", "required": ["moves"], "additionalProperties": False,
    "properties": {"moves": {"type": "array", "maxItems": MAX_ACTIONS, "items": {
        "type": "object", "required": ["item", "to"], "additionalProperties": False,
        "properties": {"item": {"type": "string"}, "to": {"type": "string"}},
    }}},
}


class InferenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class LocalModel:
    endpoint: str
    model: str
    seed: int
    max_tokens: int
    timeout: float

    def __call__(self, system, prompt):
        return self.complete(system, prompt, PLAN_SCHEMA)

    def complete(self, system, prompt, schema):
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0, "seed": self.seed, "max_tokens": self.max_tokens,
            "response_format": {"type": "json_schema", "schema": schema},
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        request = Request(self.endpoint.rstrip("/") + "/v1/chat/completions",
                          data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
            content = body["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("completion content is not text")
            return content
        except HTTPError as error:
            detail = error.read(800).decode("utf-8", errors="replace")
            raise InferenceError(f"Local model HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError) as error:
            raise InferenceError(f"Cannot reach local model at {self.endpoint}: {error}") from error
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise InferenceError(f"Invalid response from local model server: {error}") from error

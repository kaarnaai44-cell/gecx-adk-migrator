"""Invoke trusted exported Python with ADK objects and common CES aliases."""
import __future__
import inspect
from functools import lru_cache
from typing import Any, Dict, List, Optional
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.genai import types


class ExportPart(types.Part):
    @classmethod
    def from_text(cls, text):
        return cls(text=text)


class ExportResponse(LlmResponse):
    @classmethod
    def from_parts(cls, parts):
        return cls(content=types.Content(role="model", parts=parts))


class ContextAdapter:
    def __init__(self, context, aliases=None):
        self._ctx = context
        self._original_names = {value: key for key, value in (aliases or {}).items()}

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    @property
    def agent_name(self):
        return self._original_names.get(self._ctx.agent_name, self._ctx.agent_name)

    @property
    def adk_agent_name(self):
        return self._ctx.agent_name

    @property
    def variables(self):
        return self._ctx.state

    def get_variable(self, key, default=None):
        return self.variables.get(key, default)

    def set_variable(self, key, value):
        self.variables[key] = value


@lru_cache(maxsize=256)
def load_callback(file, fn):
    namespace = dict(Optional=Optional, Any=Any, Dict=Dict, List=List, CallbackContext=CallbackContext,
                     LlmRequest=LlmRequest, LlmResponse=ExportResponse, Content=types.Content,
                     Part=ExportPart, FunctionCall=types.FunctionCall, FunctionResponse=types.FunctionResponse,
                     __name__="migrated_callback", __file__=str(file))
    compiled = compile(file.read_text(encoding="utf-8"), str(file), "exec",
                       flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(compiled, namespace)
    if not callable(namespace.get(fn)):
        raise ValueError(f"{file}: expected function {fn}")
    return namespace[fn]


async def call(fn, args):
    signature = inspect.signature(fn)
    if any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values()):
        kwargs = args
    else:
        kwargs = {k: v for k, v in args.items() if k in signature.parameters}
    value = fn(**kwargs)
    return await value if inspect.isawaitable(value) else value


async def run_callback(root, record, ctx, *, aliases=None, **extra):
    if record.get("disabled"):
        return None
    filename = (root / record["file"]).resolve()
    if not filename.is_relative_to(root.resolve()):
        raise ValueError(f"Callback outside application: {filename}")
    adapter = ContextAdapter(ctx, aliases)
    kwargs = dict(callback_context=adapter, tool_context=adapter, context=adapter, **extra)
    if "args" in extra:
        kwargs["input"] = extra["args"]
    if "tool_response" in extra:
        kwargs["output"] = extra["tool_response"]
        kwargs["response"] = extra["tool_response"]
    try:
        return await call(load_callback(filename, record["function"]), kwargs)
    except Exception as err:
        raise RuntimeError(f"Port callback {record['file']}: {type(err).__name__}: {err}") from err

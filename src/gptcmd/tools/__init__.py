"""
This module contains classes that represent the tools a model can use,
and discovers the tools that installed packages provide.
Copyright 2026 Bill Dengler
This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this
file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""

import asyncio
import copy
import dataclasses
import functools
import inspect
import re
import sys
import warnings
from abc import ABC, abstractmethod
from enum import auto
from typing import Any, Callable, Dict, Optional

try:
    import pydantic
    import pydantic_core
    from typing_extensions import NotRequired, TypedDict, get_type_hints
except ImportError:
    # Without pydantic, only provider tools are available
    pydantic = None

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from backports.strenum import StrEnum

if sys.version_info < (3, 10):
    from importlib_metadata import entry_points
else:
    from importlib.metadata import entry_points


class ToolError(Exception):
    pass


class ToolMode(StrEnum):
    """
    An enumeration defining when a model may use a tool: always, only
    when the user approves each use (ask), or never
    """

    ALWAYS = auto()
    ASK = auto()
    NEVER = auto()


class Tool(ABC):
    """
    A tool that a model can use: either a CallableTool, which Gptcmd runs,
    or a ProviderTool, which the LLM provider runs.
    """

    def __init__(
        self,
        name: str,
        description: str = "",
        mode: ToolMode = ToolMode.NEVER,
        options: Optional[Dict[str, Any]] = None,
    ):
        """
        args:
            name: The name by which the model and the user refer to this
                tool
            description: What this tool does, for the model
            mode: When the model may use this tool
            options: The user's settings for this tool
        """
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ToolError(
                f"Invalid tool name {name!r}: use up to 64 letters, digits,"
                " underscores, or hyphens"
            )
        self.name: str = name
        self.description: str = description
        self.mode: ToolMode = ToolMode(mode)
        self.options: Dict[str, Any] = options if options is not None else {}

    @abstractmethod
    def configure(self, mode: ToolMode, options: Dict[str, Any]) -> "Tool":
        "Return a copy of this tool with the given mode and options."
        pass


class CallableTool(Tool):
    """
    A Python function that Gptcmd runs when the model calls it. The
    function's docstring describes the tool to the model, and its
    parameters, with their annotations, describe the arguments that
    the model supplies.
    """

    def __init__(
        self,
        func: Callable,
        name: Optional[str] = None,
        mode: ToolMode = ToolMode.NEVER,
    ):
        if pydantic is None:
            raise ToolError("Python tools require pydantic")
        super().__init__(
            name or func.__name__, inspect.getdoc(func) or "", mode
        )
        self._func = func
        hints = get_type_hints(func, include_extras=True)
        fields = {}
        for k, param in inspect.signature(func).parameters.items():
            annotation = hints.get(k, Any)
            if param.kind not in (
                param.POSITIONAL_OR_KEYWORD,
                param.KEYWORD_ONLY,
            ):
                raise ToolError(f"{self.name} must take its arguments by name")
            elif param.default is param.empty:
                fields[k] = annotation
            else:
                fields[k] = NotRequired[annotation]
        arguments = TypedDict(self.name, fields)
        arguments.__pydantic_config__ = pydantic.ConfigDict(extra="forbid")
        self._arguments = pydantic.TypeAdapter(arguments)
        # The JSON schema of the arguments that the model supplies
        self.input_schema: Dict[str, Any] = self._arguments.json_schema()

    def configure(
        self, mode: ToolMode, options: Dict[str, Any]
    ) -> "CallableTool":
        if options:
            raise ToolError(f"{self.name} does not support options")
        return CallableTool(self._func, self.name, mode)

    def validate(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check the arguments that the model supplied and return them as
        keyword arguments with which to call this tool. Raises ToolError
        if they don't suit the function.
        """
        try:
            return self._arguments.validate_python(copy.deepcopy(arguments))
        except pydantic.ValidationError as e:
            problems = []
            for error in e.errors():
                where = ".".join(map(str, error["loc"])) or "arguments"
                problems.append(f"{where}: {error['msg']}")
            raise ToolError("; ".join(problems)) from e

    def __call__(self, **kwargs) -> str:
        """
        Run the function and return its result as text for the model: a
        string as it is, and anything else as JSON.
        """
        res = self._func(**kwargs)
        if inspect.iscoroutine(res):
            # TODO: we might be able to cancel async tools when the user
            # cancels the request. For now, they run like any other tool.
            res = asyncio.run(res)
        if isinstance(res, str):
            return res
        return pydantic_core.to_json(res).decode()


class ProviderTool(Tool):
    """
    A tool provided by the LLM provider, such as a web search. Its data is the
    provider's own definition of the tool, into which the tool's options are
    merged.
    """

    def __init__(
        self,
        name: str,
        data: Dict[str, Any],
        description: str = "",
        mode: ToolMode = ToolMode.NEVER,
        options: Optional[Dict[str, Any]] = None,
    ):
        if mode == ToolMode.ASK:
            raise ToolError(f"{name} does not support ask mode")
        super().__init__(name, description, mode, options)
        self._data = data

    @property
    def data(self) -> Dict[str, Any]:
        return {**self._data, **self.options}

    def configure(
        self, mode: ToolMode, options: Dict[str, Any]
    ) -> "ProviderTool":
        return ProviderTool(
            self.name, self._data, self.description, mode, options
        )


@dataclasses.dataclass(frozen=True)
class ToolConfirmation:
    "A request for the user to approve a model's call of a tool"

    tool: CallableTool
    #: The arguments that the model supplied
    arguments: Dict[str, Any]


@functools.lru_cache(maxsize=None)
def discover_tools() -> Dict[str, CallableTool]:
    """
    Discover the tools registered via entry points, returning them by name.
    A tool that can't be loaded is skipped with a warning.
    """
    res = {}
    try:
        eps = entry_points().select(group="gptcmd.tools")
    except Exception as e:
        warnings.warn(f"Ignoring tools: {e}")
        return res
    names = [ep.name for ep in eps]
    for ep in eps:
        try:
            if names.count(ep.name) > 1:
                raise ToolError("duplicate registration")
            res[ep.name] = CallableTool(ep.load(), name=ep.name)
        except Exception as e:
            warnings.warn(f"Ignoring tool {ep.name}: {e}")
    return res

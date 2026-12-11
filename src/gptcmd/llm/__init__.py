"""
This module contains the LLMProvider class and supporting infrastructure.
Copyright 2024 Bill Dengler
This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this
file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""

import dataclasses
from abc import ABC, abstractmethod
from decimal import Decimal
from enum import Flag, auto
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Type,
    Union,
)

from ..message import (
    Message,
    MessageAttachment,
    ToolCall,
    UnknownAttachment,
)
from ..tools import (
    ProviderTool,
    Tool,
    ToolConfirmation,
    ToolError,
    ToolMode,
    discover_tools,
)


@dataclasses.dataclass
class LLMResponse:
    message: Message
    prompt_tokens: Optional[int] = None
    sampled_tokens: Optional[int] = None
    cost_in_cents: Optional[Union[int, Decimal]] = None

    def __iter__(self):
        """The default iterator for non-streaming LLMResponse objects."""
        yield self.message.content

    def close(self) -> None:
        """
        Stop generating this response. Unlike the rest of this object, this
        method may be used from another thread while the response is being
        iterated. By default, it does nothing.
        """
        pass


@dataclasses.dataclass(frozen=True)
class CompletionContext:
    """
    What the caller of LLMProvider.complete decides about the model's use
    of tools during that completion
    """

    #: Called to approve each call of a tool whose mode is ask. If unset,
    #: these calls are denied.
    confirm_callback: Optional[Callable[[ToolConfirmation], bool]] = None
    #: The maximum number of times that the model may be called again after
    #: calling tools
    max_tool_iterations: int = 20


class InvalidAPIParameterError(Exception):
    pass


class CompletionError(Exception):
    pass


class LLMProviderFeature(Flag):
    """
    An enum representing optional features that an LLMProvider might
    implement.
    """

    # Whether this LLM implements support for the name attribute
    # on Message objects. If this flag is not set, message names are likely
    # to be ignored.
    MESSAGE_NAME_FIELD = auto()

    # Whether this LLM implements support for streamed responses
    RESPONSE_STREAMING = auto()

    # Whether this LLM implements support for tools. If this flag is set,
    # complete accepts a context keyword argument (a CompletionContext).
    TOOL_CALLING = auto()


class LLMProvider(ABC):
    """
    An object which generates the most likely next Message
    given a sequence of Messages.
    """

    SUPPORTED_FEATURES: LLMProviderFeature = LLMProviderFeature(0)
    # This LLM provider's own tools
    PROVIDER_TOOLS: Sequence[ProviderTool] = ()

    def __init__(self, model: Optional[str] = None):
        self.model: Optional[str] = model or self.get_best_model()
        self._api_params: Dict[str, Any] = {}
        self._stream: bool = False
        self._tools: Dict[str, Tool] = {}

    def __init_subclass__(cls):
        cls._attachment_formatters: Dict[
            Type[MessageAttachment],
            Callable[[MessageAttachment], Dict[str, Any]],
        ] = {}

    @abstractmethod
    def complete(self, messages: Sequence[Message]) -> LLMResponse:
        pass

    @abstractmethod
    def validate_api_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Given a dict of API parameters, this method:
        Raises InvalidAPIParameterError if this model doesn't support a
        parameter defined in the dictionary.
        If the user-provided value is out of range or in the incorrect format,
        this method adjusts the value accordingly.
        """
        pass

    @property
    @abstractmethod
    def valid_models(self) -> Optional[Iterable[str]]:
        """
        A collection of model names that can be set on this LLM provider
        """
        pass

    @classmethod
    @abstractmethod
    def from_config(cls, conf: Dict):
        "Instantiate this object from a dict of configuration file parameters."
        pass

    @property
    def stream(self) -> bool:
        return (
            self._stream
            and LLMProviderFeature.RESPONSE_STREAMING
            in self.SUPPORTED_FEATURES
        )

    @stream.setter
    def stream(self, val: bool):
        if (
            LLMProviderFeature.RESPONSE_STREAMING
            not in self.SUPPORTED_FEATURES
        ):
            raise NotImplementedError(
                "Response streaming is not supported by this LLM"
            )
        self._stream = val

    @property
    def api_params(self) -> Dict[str, Any]:
        return self._api_params.copy()

    def set_api_param(self, key: str, value: Any) -> Any:
        """Set an API parameter after validating it."""
        new_params = self._api_params.copy()
        new_params[key] = value
        validated_params = self.validate_api_params(new_params)
        self._api_params = validated_params
        return validated_params.get(key)

    def unset_api_param(self, key: Optional[str] = None) -> None:
        if key is None:
            self._api_params = {}
        else:
            try:
                del self._api_params[key]
            except KeyError:
                raise InvalidAPIParameterError(f"{key} not set")

    def update_api_params(self, params: Dict[str, Any]) -> None:
        """Update multiple API parameters at once after validating them."""
        new_params = self._api_params.copy()
        new_params.update(params)
        validated_params = self.validate_api_params(new_params)
        self._api_params = validated_params

    @property
    def tools(self) -> Dict[str, Tool]:
        """
        The tools that this provider's models can use, by name, each with
        the mode and options set for it on this provider
        """
        if LLMProviderFeature.TOOL_CALLING not in self.SUPPORTED_FEATURES:
            return {}
        res: Dict[str, Tool] = dict(discover_tools())
        res.update({tool.name: tool for tool in self.PROVIDER_TOOLS})
        res.update(self._tools)
        return res

    @property
    def active_tools(self) -> Dict[str, Tool]:
        "The tools that models are currently allowed to use, by name"
        tools = {tool.name: tool for tool in self.PROVIDER_TOOLS}
        tools.update(self._tools)
        return {k: v for k, v in tools.items() if v.mode != ToolMode.NEVER}

    def configure_tool(
        self,
        name: str,
        mode: ToolMode,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tool:
        """
        Set when models may use a tool and, if provided, the tool's
        options, after validating them.
        """
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool {name}")
        if mode not in list(ToolMode):
            raise ToolError(f"Unknown tool mode {mode}")
        if options is None:
            options = tool.options
        elif not isinstance(options, dict):
            raise ToolError("A tool's options must be a dictionary")
        res = tool.configure(ToolMode(mode), options)
        self._tools[name] = res
        return res

    @abstractmethod
    def get_best_model(self) -> str:
        """
        This method returns the name of the most capable model offered by
        this provider.
        """
        pass

    @classmethod
    def register_attachment_formatter(
        cls, attachment_type: Type[MessageAttachment]
    ):
        def decorator(func: Callable[[MessageAttachment], Dict[str, Any]]):
            cls._attachment_formatters[attachment_type] = func
            return func

        return decorator

    def format_attachment(
        self, attachment: MessageAttachment
    ) -> Dict[str, Any]:
        if isinstance(attachment, UnknownAttachment):
            raise ValueError(
                f"{attachment.type} attachments are not supported. Perhaps you"
                " need to update Gptcmd or install a package?"
            )
        for cls in self.__class__.__mro__:
            formatter = getattr(cls, "_attachment_formatters", {}).get(
                type(attachment)
            )
            if formatter:
                return formatter(attachment)
        raise ValueError(
            f"{type(attachment).__name__} attachments aren't supported by"
            " this LLM"
        )


class CompletionResponse(LLMResponse):
    """
    An LLMResponse that lets the model use tools. It requests a response
    from the model and, as it's iterated, runs the tools that the model
    called and requests another response with their results, until the
    model stops calling tools.
    """

    def __init__(
        self,
        generate: Callable[[Sequence[Message]], LLMResponse],
        messages: Sequence[Message],
        tools: Dict[str, Tool],
        context: Optional[CompletionContext] = None,
    ):
        """
        args:
            generate: A function that requests one response from the model
                to a sequence of messages. The message of the response it
                returns holds the model's tool calls.
            messages: The messages to which the model should respond
            tools: The tools that the model may use, by name
            context: The context passed to LLMProvider.complete
        """
        super().__init__(Message(content="", role=""))
        self._generate = generate
        self._messages = messages
        self._tools = tools
        self._context = context or CompletionContext()
        self._current = generate(messages)
        self._closed = False
        self._chunks = self._run()

    def __iter__(self):
        return self._chunks

    def close(self) -> None:
        self._closed = True
        self._current.close()

    def _run(self) -> Iterator[str]:
        # The responses in which the model called tools that then ran
        finished: List[LLMResponse] = []
        try:
            while not self._closed:
                try:
                    for chunk in self._current:
                        if self._closed:
                            return
                        self._update(finished)
                        yield chunk
                except CompletionError:
                    if self._current.cost_in_cents is not None:
                        # Count what a response that failed had cost
                        self._update(finished)
                    raise
                self._update(finished, ended=not self._closed)
                calls = [
                    call
                    for call in self._current.message.tool_calls
                    if not call.hosted
                ]
                if not calls:
                    return
                if len(finished) >= self._context.max_tool_iterations:
                    raise CompletionError("Too many model tool calls")
                finished.append(self._current)
                for call in calls:
                    if call.result is None and not self._closed:
                        self._run_tool(call)
                if not self._closed:
                    self._current = self._generate(
                        [*self._messages, *(res.message for res in finished)]
                    )
        finally:
            _end_tool_calls(self.message)
            self._current.close()

    def _update(
        self, finished: List[LLMResponse], ended: bool = False
    ) -> None:
        "Bring this response up to date with the model's latest one"
        msg = self._current.message
        # While a response is still empty, the last step stays the message
        if ended or msg.content or msg.tool_calls or not self.message.role:
            self.message = dataclasses.replace(
                msg,
                role=msg.role or self.message.role,
                steps=[res.message for res in finished],
            )
        for attr in ("prompt_tokens", "sampled_tokens", "cost_in_cents"):
            vals = [getattr(res, attr) for res in (*finished, self._current)]
            setattr(self, attr, None if None in vals else sum(vals))

    def _run_tool(self, call: ToolCall) -> None:
        "Run a tool that the model called, storing the result on the call"
        tool = self._tools.get(call.name)
        confirm = self._context.confirm_callback
        try:
            if not callable(tool) or tool.mode == ToolMode.NEVER:
                raise ToolError(f"There is no tool named {call.name}")
            kwargs = tool.validate(call.arguments)
            if tool.mode == ToolMode.ASK and not (
                confirm and confirm(ToolConfirmation(tool, call.arguments))
            ):
                raise ToolError("Request blocked by user")
            call.result = tool(**kwargs)
        except (Exception, SystemExit) as e:
            call.is_error = True
            if isinstance(e, ToolError):
                call.result = str(e)
            else:
                call.result = f"{type(e).__name__}: {e}"


def _end_tool_calls(message: Message) -> None:
    "Record a message's tool calls that still have no result as failed"
    for step in (*message.steps, message):
        for call in step.tool_calls:
            if call.result is None:
                call.result = (
                    "The request ended before this tool returned a result"
                )
                call.is_error = True

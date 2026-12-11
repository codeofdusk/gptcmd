import unittest
from unittest import mock

from gptcmd.llm import (
    CompletionContext,
    CompletionError,
    CompletionResponse,
    InvalidAPIParameterError,
    LLMProvider,
    LLMProviderFeature,
    LLMResponse,
)
from gptcmd.message import Message, MessageRole, ToolCall
from gptcmd.tools import CallableTool, ProviderTool, ToolError, ToolMode
from typing import Dict, Sequence


class CactusProvider(LLMProvider):
    @classmethod
    def from_config(cls, conf: Dict):
        return cls(**conf)

    def complete(self, messages: Sequence[Message]) -> LLMResponse:
        return LLMResponse(Message(content="Cactus cactus!", role="assistant"))

    def validate_api_params(self, params):
        if "invalid_param" in params:
            raise InvalidAPIParameterError("Invalid parameter")
        return params

    @property
    def valid_models(self):
        return ["saguaro-1", "saguaro-2"]

    def get_best_model(self):
        return "saguaro-2"


class ToolCactusProvider(CactusProvider):
    SUPPORTED_FEATURES = LLMProviderFeature.TOOL_CALLING
    PROVIDER_TOOLS = (ProviderTool("web_search", {"type": "web_search"}),)


def divide(dividend: int, divisor: int = 2) -> float:
    "Divide one number by another."
    return dividend / divisor


def reply(content: str, *tool_calls: ToolCall, **kwargs) -> LLMResponse:
    return LLMResponse(
        Message(
            content=content,
            role=MessageRole.ASSISTANT,
            tool_calls=list(tool_calls),
        ),
        **kwargs,
    )


class StreamedReply(LLMResponse):
    def __init__(self, *chunks: str):
        super().__init__(Message(content="", role=MessageRole.ASSISTANT))
        self._chunks = iter(chunks)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        chunk = next(self._chunks)
        self.message.content += chunk
        return chunk

    def close(self):
        self.closed = True


class TestLLMProvider(unittest.TestCase):
    def setUp(self):
        self.llm = CactusProvider()

    def test_init(self):
        self.assertEqual(self.llm.model, "saguaro-2")
        self.assertEqual(self.llm._api_params, {})
        self.assertFalse(self.llm.stream)

    def test_set_api_param_valid(self):
        self.llm.set_api_param("temperature", 0.8)
        self.assertEqual(self.llm._api_params["temperature"], 0.8)

    def test_set_api_param_invalid(self):
        with self.assertRaises(InvalidAPIParameterError):
            self.llm.set_api_param("invalid_param", "value")

    def test_update_api_params_valid(self):
        self.llm.update_api_params({"temperature": 0.8, "max_tokens": 100})
        self.assertEqual(self.llm._api_params["temperature"], 0.8)
        self.assertEqual(self.llm._api_params["max_tokens"], 100)

    def test_update_api_params_invalid(self):
        with self.assertRaises(InvalidAPIParameterError):
            self.llm.update_api_params(
                {"temperature": 0.8, "invalid_param": "value"}
            )

    def test_complete(self):
        messages = [Message(content="Hello", role="user")]
        response = self.llm.complete(messages)
        self.assertIsInstance(response, LLMResponse)
        self.assertEqual(response.message.content, "Cactus cactus!")
        self.assertEqual(response.message.role, "assistant")

    def test_default_text_iter(self):
        messages = [Message(content="Testing testing", role="user")]
        response = self.llm.complete(messages)
        self.assertIsInstance(response, LLMResponse)
        buf = ""
        for chunk in response:
            buf += chunk
        self.assertEqual(buf, "Cactus cactus!")

    def test_valid_models(self):
        self.assertEqual(self.llm.valid_models, ["saguaro-1", "saguaro-2"])

    def test_get_best_model(self):
        self.assertEqual(self.llm.get_best_model(), "saguaro-2")

    def test_tools_unsupported(self):
        self.assertEqual(self.llm.tools, {})
        with self.assertRaises(ToolError):
            self.llm.configure_tool("divide", ToolMode.ALWAYS)


class TestLLMProviderTools(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch(
            "gptcmd.llm.discover_tools",
            return_value={"divide": CallableTool(divide)},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.llm = ToolCactusProvider()

    def test_tools(self):
        self.assertEqual(list(self.llm.tools), ["divide", "web_search"])
        for tool in self.llm.tools.values():
            self.assertEqual(tool.mode, ToolMode.NEVER)
        self.assertEqual(self.llm.active_tools, {})

    def test_configure_tool(self):
        tool = self.llm.configure_tool("divide", "ask")
        self.assertEqual(tool.mode, ToolMode.ASK)
        self.assertEqual(self.llm.tools["divide"], tool)
        self.assertEqual(list(self.llm.active_tools), ["divide"])
        self.llm.configure_tool("divide", ToolMode.NEVER)
        self.assertEqual(self.llm.active_tools, {})

    def test_configure_provider_tool(self):
        self.llm.configure_tool("web_search", "always", {"max_uses": 3})
        self.assertEqual(
            self.llm.active_tools["web_search"].data,
            {"type": "web_search", "max_uses": 3},
        )
        # A tool keeps its options unless they're replaced
        tool = self.llm.configure_tool("web_search", ToolMode.NEVER)
        self.assertEqual(tool.options, {"max_uses": 3})
        self.llm.configure_tool("web_search", ToolMode.ALWAYS, {})
        self.assertEqual(self.llm.tools["web_search"].options, {})

    def test_configure_tool_invalid(self):
        for args in (
            ("multiply", "always"),
            ("divide", "sometimes"),
            ("divide", "always", "divisor=4"),
            ("divide", "always", {"divisor": 4}),
            ("web_search", "ask"),
        ):
            with self.assertRaises(ToolError):
                self.llm.configure_tool(*args)
        self.assertEqual(self.llm.active_tools, {})


class TestCompletionResponse(unittest.TestCase):
    def setUp(self):
        self.tools = {"divide": CallableTool(divide, mode=ToolMode.ALWAYS)}
        self.messages = [Message(content="Halve 10", role=MessageRole.USER)]
        self.requests = []

    def complete(
        self, *responses: LLMResponse, **kwargs
    ) -> CompletionResponse:
        "Complete with the model returning each provided response in turn"
        remaining = iter(responses)

        def generate(messages):
            self.requests.append(list(messages))
            return next(remaining)

        res = CompletionResponse(generate, self.messages, self.tools, **kwargs)
        self.text = "".join(res)
        return res

    def call(self, **arguments) -> ToolCall:
        return ToolCall("call_1", "divide", arguments)

    def test_no_tool_calls(self):
        res = self.complete(reply("Five", prompt_tokens=3, sampled_tokens=1))
        self.assertEqual(self.text, "Five")
        self.assertEqual(res.message.content, "Five")
        self.assertEqual(res.message.steps, [])
        self.assertEqual(self.requests, [self.messages])
        self.assertEqual((res.prompt_tokens, res.sampled_tokens), (3, 1))
        self.assertIsNone(res.cost_in_cents)

    def test_tool_call(self):
        call = self.call(dividend=10)
        step = reply("Dividing.", call, prompt_tokens=3, cost_in_cents=1)
        res = self.complete(
            step, reply("Five", prompt_tokens=9, cost_in_cents=2)
        )
        self.assertEqual(call.result, "5.0")
        self.assertFalse(call.is_error)
        # The model is sent its tool calls, which hold their results
        self.assertEqual(
            self.requests, [self.messages, [*self.messages, step.message]]
        )
        self.assertEqual(self.text, "Dividing.Five")
        self.assertEqual(res.message.content, "Five")
        self.assertEqual(res.message.steps, [step.message])
        self.assertEqual(res.prompt_tokens, 12)
        self.assertEqual(res.cost_in_cents, 3)
        self.assertIsNone(res.sampled_tokens)

    def test_tool_call_fails(self):
        for arguments, result in (
            ({"dividend": 1, "divisor": 0}, "ZeroDivisionError: division by"),
            ({"divisor": 2}, "dividend: Field required"),
        ):
            call = self.call(**arguments)
            self.complete(reply("", call), reply("Sorry"))
            self.assertTrue(call.result.startswith(result), call.result)
            self.assertTrue(call.is_error)

    def test_unavailable_tool_call(self):
        self.tools["web_search"] = ProviderTool(
            "web_search", {}, mode=ToolMode.ALWAYS
        )
        self.tools["never"] = CallableTool(divide, name="never")
        for name in ("multiply", "web_search", "never"):
            call = ToolCall("call_1", name, {"dividend": 10})
            self.complete(reply("", call), reply("Sorry"))
            self.assertEqual(call.result, f"There is no tool named {name}")
            self.assertTrue(call.is_error)

    def test_calls_with_results_are_not_run(self):
        invalid = ToolCall.from_json("call_1", "divide", "{")
        self.complete(reply("", invalid), reply("Sorry"))
        self.assertTrue(invalid.result.startswith("Invalid arguments"))
        hosted = ToolCall("call_2", "web_search", hosted=True, result="Hi")
        res = self.complete(reply("Done", hosted))
        self.assertEqual(res.message.tool_calls, [hosted])
        self.assertEqual(hosted.result, "Hi")

    def test_ask(self):
        self.tools["divide"] = self.tools["divide"].configure("ask", {})
        confirm = mock.Mock(return_value=True)
        context = CompletionContext(confirm_callback=confirm)
        call = self.call(dividend=10)
        self.complete(reply("", call), reply("Five"), context=context)
        self.assertEqual(call.result, "5.0")
        confirmation = confirm.call_args[0][0]
        self.assertEqual(confirmation.tool, self.tools["divide"])
        self.assertEqual(confirmation.arguments, {"dividend": 10})

    def test_ask_denied(self):
        self.tools["divide"] = self.tools["divide"].configure("ask", {})
        for context in (
            CompletionContext(confirm_callback=lambda confirmation: False),
            None,
        ):
            call = self.call(dividend=10)
            self.complete(reply("", call), reply("OK"), context=context)
            self.assertEqual(call.result, "Request blocked by user")
            self.assertTrue(call.is_error)

    def test_ask_only_about_valid_calls(self):
        self.tools["divide"] = self.tools["divide"].configure("ask", {})
        confirm = mock.Mock(return_value=True)
        context = CompletionContext(confirm_callback=confirm)
        self.complete(reply("", self.call()), reply("OK"), context=context)
        confirm.assert_not_called()

    def test_max_tool_iterations(self):
        calls = [self.call(dividend=i) for i in range(3)]
        context = CompletionContext(max_tool_iterations=2)
        remaining = iter(reply(str(i), call) for i, call in enumerate(calls))
        res = CompletionResponse(
            lambda messages: next(remaining),
            self.messages,
            self.tools,
            context,
        )
        with self.assertRaises(CompletionError):
            for chunk in res:
                pass
        self.assertEqual([call.result for call in calls[:2]], ["0.0", "0.5"])
        # What the model had done is kept
        self.assertEqual(res.message.tool_calls, [calls[2]])
        self.assertEqual(len(res.message.steps), 2)
        self.assertEqual(
            calls[2].result,
            "The request ended before this tool returned a result",
        )
        self.assertTrue(calls[2].is_error)

    def test_close(self):
        streamed = StreamedReply("Fi", "ve", "!")
        res = CompletionResponse(
            lambda messages: streamed, self.messages, self.tools
        )
        chunks = iter(res)
        self.assertEqual(next(chunks), "Fi")
        res.close()
        self.assertTrue(streamed.closed)
        self.assertEqual(list(chunks), [])
        self.assertEqual(res.message.content, "Fi")

    def test_close_between_tool_calls(self):
        calls = [self.call(dividend=10), self.call(dividend=20)]

        def divide_and_close(dividend: int) -> float:
            res.close()
            return dividend / 2

        self.tools["divide"] = CallableTool(
            divide_and_close, "divide", ToolMode.ALWAYS
        )
        remaining = iter((reply("", *calls), reply("Five")))
        res = CompletionResponse(
            lambda messages: next(remaining), self.messages, self.tools
        )
        self.assertEqual("".join(res), "")
        # The model isn't called again
        self.assertEqual(next(remaining).message.content, "Five")
        self.assertEqual(calls[0].result, "5.0")
        self.assertEqual(
            calls[1].result,
            "The request ended before this tool returned a result",
        )


if __name__ == "__main__":
    unittest.main()

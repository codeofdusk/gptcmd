import dataclasses
import unittest
import warnings
from typing import List
from unittest import mock

from gptcmd.tools import (
    CallableTool,
    ProviderTool,
    ToolError,
    ToolMode,
    discover_tools,
)

"""
This module contains unit tests for tool definitions and discovery.
Copyright 2026 Bill Dengler
This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this
file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""


@dataclasses.dataclass
class Place:
    city: str
    country: str = "US"


def get_weather(place: Place, units: str = "metric"):
    "Get the current weather somewhere."
    return {"city": place.city, "units": units, "temperature": 20}


def shout(text: str) -> str:
    return text.upper()


class TestCallableTool(unittest.TestCase):
    def setUp(self):
        self.tool = CallableTool(get_weather)

    def test_init(self):
        self.assertEqual(self.tool.name, "get_weather")
        self.assertEqual(
            self.tool.description, "Get the current weather somewhere."
        )
        self.assertEqual(self.tool.mode, ToolMode.NEVER)
        self.assertEqual(self.tool.options, {})
        self.assertTrue(callable(self.tool))

    def test_init_custom_name(self):
        self.assertEqual(CallableTool(shout, name="yell").name, "yell")

    def test_init_invalid_name(self):
        with self.assertRaises(ToolError):
            CallableTool(shout, name="not a name")

    def test_init_variadic(self):
        with self.assertRaises(ToolError):
            CallableTool(lambda *args: None, name="variadic")

    def test_input_schema(self):
        schema = self.tool.input_schema
        self.assertEqual(schema["type"], "object")
        self.assertEqual(list(schema["properties"]), ["place", "units"])
        self.assertEqual(schema["required"], ["place"])
        self.assertEqual(schema["properties"]["units"]["type"], "string")
        self.assertFalse(schema["additionalProperties"])

    def test_validate(self):
        kwargs = self.tool.validate({"place": {"city": "Tucson"}})
        self.assertEqual(kwargs, {"place": Place("Tucson")})

    def test_validate_invalid(self):
        for arguments in (
            {},
            {"place": {"city": "Tucson"}, "when": "now"},
            {"place": "Tucson"},
            [],
        ):
            with self.assertRaises(ToolError):
                self.tool.validate(arguments)

    def test_validate_describes_problems(self):
        with self.assertRaises(ToolError) as cm:
            self.tool.validate({"place": {}, "units": 5})
        self.assertEqual(
            str(cm.exception),
            "place.city: Field required; units: Input should be a valid"
            " string",
        )

    def test_call(self):
        self.assertEqual(
            self.tool(place=Place("Tucson")),
            '{"city":"Tucson","units":"metric","temperature":20}',
        )

    def test_call_returns_strings_unchanged(self):
        self.assertEqual(CallableTool(shout)(text="cactus"), "CACTUS")

    def test_configure(self):
        tool = self.tool.configure(ToolMode.ASK, {})
        self.assertEqual(tool.mode, ToolMode.ASK)
        self.assertEqual(tool.name, "get_weather")
        self.assertEqual(self.tool.mode, ToolMode.NEVER)

    def test_configure_options(self):
        with self.assertRaises(ToolError):
            self.tool.configure(ToolMode.ALWAYS, {"units": "metric"})


class TestProviderTool(unittest.TestCase):
    def setUp(self):
        self.tool = ProviderTool("web_search", {"type": "web_search"})

    def test_init(self):
        self.assertFalse(callable(self.tool))
        self.assertEqual(self.tool.mode, ToolMode.NEVER)
        self.assertEqual(self.tool.data, {"type": "web_search"})

    def test_configure(self):
        tool = self.tool.configure(ToolMode.ALWAYS, {"max_uses": 3})
        self.assertEqual(tool.mode, ToolMode.ALWAYS)
        self.assertEqual(tool.data, {"type": "web_search", "max_uses": 3})
        self.assertEqual(self.tool.data, {"type": "web_search"})

    def test_configure_ask(self):
        with self.assertRaises(ToolError):
            self.tool.configure(ToolMode.ASK, {})


class TestDiscoverTools(unittest.TestCase):
    def setUp(self):
        discover_tools.cache_clear()
        self.addCleanup(discover_tools.cache_clear)

    def discover(self, **entries) -> List[str]:
        eps = []
        for name, func in entries.items():
            ep = mock.Mock()
            ep.name = name
            ep.load.side_effect = [func]
            eps.append(ep)
        with mock.patch("gptcmd.tools.entry_points") as entry_points:
            entry_points.return_value.select.return_value = eps
            res = discover_tools()
        entry_points.return_value.select.assert_called_with(
            group="gptcmd.tools"
        )
        return res

    def test_discover(self):
        tools = self.discover(weather=get_weather, shout=shout)
        self.assertEqual(list(tools), ["weather", "shout"])
        self.assertEqual(tools["weather"].name, "weather")
        self.assertEqual(tools["shout"](text="hi"), "HI")

    def test_discover_skips_broken_tools(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tools = self.discover(
                shout=shout, broken=ImportError("No module named cactus")
            )
        self.assertEqual(list(tools), ["shout"])
        self.assertEqual(len(caught), 1)
        self.assertIn("Ignoring tool broken", str(caught[0].message))


if __name__ == "__main__":
    unittest.main()

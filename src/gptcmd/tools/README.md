# Tools

Gptcmd lets large language models (LLMs) use tools: Python functions that fetch information or perform actions on a model's behalf. This document demonstrates how to write a tool and make it available to Gptcmd. To learn how to let models use the tools you've installed, see the [Gptcmd readme](../../../README.md#tools). To learn how to support tools in an LLM provider, see the [provider documentation](../llm/README.md#tools).

A tool is a Python function. The LLM calls the tool by its name, reads its docstring to learn what it does, and supplies an argument for each of its parameters. When the LLM calls a tool, Gptcmd runs the function and sends the LLM what it returned.

## Building a tool

To show how the process works, we'll build a simple tool that rolls dice. To start, create a directory called `gptcmd-dice-tool`.

### Packaging metadata

In your `gptcmd-dice-tool` directory, create a file called `pyproject.toml` with the following content:

``` toml
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "gptcmd-dice-tool"
version = "0.1.0"
dependencies = ["gptcmd >= 2.5.0"]
```

More information about the `pyproject.toml` format can be found in the [relevant section of the Python Packaging Tutorial](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/).

Gptcmd uses a [packaging entry point](https://packaging.python.org/en/latest/specifications/entry-points/) to find tools. The name of the entry point is the name of the tool, which may contain up to 64 letters, digits, underscores, and hyphens. Add this to the end of `pyproject.toml`:

``` toml
[project.entry-points."gptcmd.tools"]
roll_dice = "gptcmd_dice_tool.dice:roll_dice"
```

Create an `src` directory inside `gptcmd-dice-tool`. Inside that directory, create a subdirectory called `gptcmd_dice_tool`. Create an empty file at `gptcmd-dice-tool/src/gptcmd_dice_tool/__init__.py` so that Python considers this directory a package.

### Tool implementation

Create a new file, `gptcmd-dice-tool/src/gptcmd_dice_tool/dice.py`, with the following content:

``` python
import random
from typing import List


def roll_dice(count: int, sides: int = 6) -> List[int]:
    "Roll some dice and return the number that each one shows."
    return [random.randint(1, sides) for _ in range(count)]
```

The parameters tell the LLM which arguments to supply. Since `sides` has a default value, the LLM may omit it. Gptcmd uses [pydantic](https://docs.pydantic.dev/) to describe the parameters to the LLM and to check the arguments that it supplies, so parameters can be annotated with any [type that pydantic supports](https://docs.pydantic.dev/latest/concepts/types/), such as a dataclass or an enumeration. A tool must accept all of its arguments by name, so parameters like `*args` aren't supported.

A tool can return a string, which is sent to the LLM unchanged, or any value that pydantic can convert to JSON. If a tool raises an exception, the LLM is told what went wrong and can try something else.

Gptcmd doesn't always call a tool from the same thread, or from the thread that imported it, so a tool shouldn't keep anything that belongs to one thread (such as a database connection) between calls. If the user cancels a request while a tool is running, the tool isn't interrupted: it keeps running in the background, and the LLM might call it again before it returns.

### Testing the tool

Let's install and try out the new tool. From the `gptcmd-dice-tool` directory, run `pip install .` to install the tool package. During tool development, you might want to do an [editable install](https://pip.pypa.io/en/latest/topics/local-project-installs/) (`pip install -e .`) so that you don't need to reinstall the package after each change.

After the tool is installed, start Gptcmd, allow the LLM to use the tool, and test it:

```
(gpt-4o) tool roll_dice always
roll_dice set to always
(gpt-4o) say Roll two dice.
...
You rolled a 3 and a 5.
```

### Optional features

#### Parameter descriptions

To tell the LLM more about a parameter, annotate it with a pydantic [`Field`](https://docs.pydantic.dev/latest/concepts/fields/). Import `Annotated` from `typing` (or from `typing_extensions` on Python 3.8) and `Field` from `pydantic`, then change the function's signature:

``` python
def roll_dice(
    count: Annotated[int, Field(description="How many dice to roll", ge=1)],
    sides: int = 6,
) -> List[int]:
```

A `Field` can also constrain a parameter: here, the LLM must roll at least one dice.

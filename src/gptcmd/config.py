"""
This module contains the ConfigManager class, which controls Gptcmd's
config system.
Copyright 2024 Bill Dengler
This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this
file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""

import dataclasses
import json
import os
import platform
import shlex
import shutil
import sys
import urllib.request
import warnings
from functools import cached_property
from importlib import resources
from packaging.version import parse as parse_version
from typing import Any, Dict, List, Optional, Set, Tuple, Type, Union

if sys.version_info < (3, 10):
    from importlib_metadata import entry_points
else:
    from importlib.metadata import entry_points
if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from . import __version__
from .llm import LLMProvider
from .llm.openai import AzureAI, OpenAI
from .tools import ToolError

DEFAULT_PROVIDERS: Dict[str, Type[LLMProvider]] = {
    "openai": OpenAI,
    "azure": AzureAI,
}


class ConfigError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Account:
    name: str
    provider: dataclasses.InitVar[Union[LLMProvider, Type[LLMProvider]]]
    _conf: Dict[str, Any] = dataclasses.field(
        default_factory=dict, repr=False, compare=False, hash=False
    )
    _provider_cls: Type[LLMProvider] = dataclasses.field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self, provider):
        if isinstance(provider, LLMProvider):
            object.__setattr__(self, "_provider_cls", type(provider))
            # bypass cached_property
            object.__setattr__(self, "provider", provider)
        elif isinstance(provider, type) and issubclass(provider, LLMProvider):
            object.__setattr__(self, "_provider_cls", provider)
        else:
            raise TypeError(
                "provider must be an LLMProvider instance or subclass"
            )

    @cached_property
    def provider(self) -> LLMProvider:
        conf = self._conf.copy()
        tools = conf.pop("tools", {})
        if not isinstance(tools, dict):
            raise ConfigError(f"Tools for account {self.name} must be a table")
        try:
            res = self._provider_cls.from_config(conf)
        except Exception as e:
            raise ConfigError(f"Can't configure account {self.name}: {e}") from e
        for name, settings in tools.items():
            if not isinstance(settings, dict):
                settings = {"mode": settings}
            try:
                res.configure_tool(
                    name, settings.get("mode"), settings.get("options")
                )
            except ToolError as e:
                raise ConfigError(
                    f"Can't configure tool {name} for account {self.name}: {e}"
                ) from e
        return res


class ConfigManager:
    "Handles Gptcmd's configuration system."

    SYSTEM_MACRO_PREFIX = "__"
    SYSTEM_MACRO_SUFFIX = "__"
    # Basenames for macros reserved for internal use
    _SYSTEM_MACRO_BASENAMES: Set[str] = set()

    def __init__(
        self,
        config: Dict,
        providers: Optional[Dict[str, Type[LLMProvider]]] = None,
    ):
        """
        Initialize the ConfigManager with a configuration dictionary.
        """
        # Validate the provided config
        if "schema_version" not in config:
            raise ConfigError("Missing 'schema_version'")

        conf = self._load_sample_config()

        my_major = int(conf.pop("schema_version").split(".")[0])
        their_major = int(str(config["schema_version"]).split(".")[0])
        if their_major > my_major:
            raise ConfigError(
                "This configuration is too new for the current version "
                "of Gptcmd!"
            )

        conf.update(config)
        self.conf = conf
        if providers is None:
            providers = self.__class__._discover_external_providers(
                initial_providers=DEFAULT_PROVIDERS
            )
        self.accounts = self._configure_accounts(
            self.conf["accounts"], providers
        )
        # Validate the default account immediately; others stay lazy-loaded
        _ = self.default_account.provider

    @classmethod
    def _discover_external_providers(
        cls,
        initial_providers: Optional[Dict[str, Type[LLMProvider]]] = None,
    ) -> Dict[str, Type[LLMProvider]]:
        """
        Discover external providers registered via entry points.
        """
        res: Dict[str, Type[LLMProvider]] = {}
        if initial_providers:
            res.update(initial_providers)
        for ep in cls._iter_provider_entry_points():
            try:
                provider_cls = ep.load()
            except Exception as e:
                warnings.warn(f"Ignoring provider {ep.name}: {e}")
                continue
            if ep.name in res:

                def fully_qualified_name(cls):
                    return cls.__module__ + "." + cls.__qualname__

                raise ConfigError(
                    f"Duplicate registration for {ep.name}:"
                    f" {fully_qualified_name(res[ep.name])} and"
                    f" {fully_qualified_name(provider_cls)}"
                )
            else:
                res[ep.name] = provider_cls
        return res

    @classmethod
    def from_toml(cls, path: Optional[str] = None):
        """
        Create a ConfigManager instance from a TOML file.
        """
        if path is None:
            config_root = cls._get_config_root()
            config_path = os.path.join(config_root, "config.toml")
            if not os.path.exists(config_path):
                os.makedirs(config_root, exist_ok=True)
                with resources.path(
                    "gptcmd", "config_sample.toml"
                ) as sample_path:
                    shutil.copy(sample_path, config_path)
        else:
            config_path = path

        try:
            with open(config_path, "rb") as fin:
                return cls(tomllib.load(fin))
        except (OSError, ValueError) as e:
            raise ConfigError(str(e)) from e

    def _configure_accounts(
        self, account_config: Dict, providers: Dict[str, Type[LLMProvider]]
    ) -> Dict[str, Account]:
        res = {}
        for name, conf in account_config.items():
            if "provider" not in conf:
                raise ConfigError(f"Account {name} has no provider specified")
            provider_cls = providers.get(conf["provider"])
            if not provider_cls:
                raise ConfigError(
                    f"Provider {conf['provider']} is not available. Perhaps"
                    " you need to install it?"
                )
            res[name] = Account(
                name=name,
                provider=provider_cls,
                _conf=conf.copy(),
            )
        return res

    @property
    def default_account(self) -> Account:
        try:
            return self.accounts.get(
                "default",
                next(
                    iter(self.accounts.values())
                ),  # The first configured account
            )
        except StopIteration:
            raise ConfigError("No default account configured")

    @property
    def editor(self) -> List[str]:
        posix = platform.system().lower() != "windows"
        editor = (
            self.conf.get("editor") or self.__class__._get_default_editor()
        )
        args = shlex.split(editor, posix=posix)
        return args if posix else [a.strip('"') for a in args]

    @cached_property
    def macros(self) -> Dict[str, str]:
        section = self.conf.get("macros", {})
        if not isinstance(section, dict):
            raise ConfigError("Macros section must be a table")
        for k, v in section.items():
            if not isinstance(k, str):
                raise ConfigError("Macro names must be strings")
            if any(c.isspace() for c in k):
                raise ConfigError(
                    f"Macro name {k!r} cannot contain whitespace"
                )
            if not isinstance(v, str):
                raise ConfigError(f"Macro {k!r} must be a string")
            if (
                k.startswith(self.SYSTEM_MACRO_PREFIX)
                and k.endswith(self.SYSTEM_MACRO_SUFFIX)
                and k not in self.valid_system_macro_names
            ):
                raise ConfigError(f"Unknown system macro {k!r}")
        return section.copy()

    @property
    def valid_system_macro_names(self):
        """Complete system macro names (for validation)"""
        return {
            (
                self.__class__.SYSTEM_MACRO_PREFIX
                + name
                + self.__class__.SYSTEM_MACRO_SUFFIX
            )
            for name in self.__class__._SYSTEM_MACRO_BASENAMES
        }

    @staticmethod
    def _get_config_root():
        """Get the root directory for the configuration file."""
        system = platform.system().lower()
        if system == "windows":
            base_path = os.environ.get("APPDATA") or os.path.expanduser("~")
        elif system == "darwin":
            base_path = os.path.expanduser("~/Library/Application Support")
        else:
            base_path = os.environ.get(
                "XDG_CONFIG_HOME"
            ) or os.path.expanduser("~/.config")
        return os.path.join(base_path, "gptcmd")

    @staticmethod
    def _load_sample_config():
        "Load the sample configuration file as a dict"
        with resources.open_binary("gptcmd", "config_sample.toml") as fin:
            return tomllib.load(fin)

    @staticmethod
    def _get_default_editor():
        system = platform.system().lower()
        if system == "windows":
            # On Windows, default to notepad
            return "notepad"
        else:
            # On Unix-like systems, use the EDITOR environment variable if set
            editor = os.environ.get("EDITOR")
            if editor:
                return editor
            else:
                # Try common editors in order of preference
                for cmd in ("nano", "emacs", "vim", "ed", "vi"):
                    if shutil.which(cmd):
                        return cmd
                raise ConfigError("No editor available")

    @staticmethod
    def _iter_provider_entry_points():
        """
        Yield provider entry points registered in the entry point group.
        Returns an empty tuple if discovery fails.
        """
        GROUP = "gptcmd.providers"
        try:
            eps = entry_points()
            return eps.select(group=GROUP)
        except Exception as e:
            warnings.warn(f"Ignoring providers: {e}")
            return ()

    @staticmethod
    def _is_updatable_distribution(dist) -> bool:
        """
        Return True if the distribution appears to be a standard PyPI install,
        False otherwise or on error.
        """
        try:
            files = dist.files or ()
            for f in files:
                if str(f).endswith("direct_url.json"):
                    p = dist.locate_file(f)
                    with open(p, "r", encoding="utf-8") as fin:
                        data = json.load(fin)
                    if data.get("dir_info", {}).get("editable"):
                        return False
                    url = (
                        data.get("archive_info", {}).get("url")
                        or data.get("url")
                        or ""
                    )
                    vcs_prefixes = ("git+", "hg+", "svn+", "bzr+")
                    if any(url.startswith(pref) for pref in vcs_prefixes):
                        return False
                    if url.startswith("file://"):
                        return False
                    if url and not (
                        "files.pythonhosted.org" in url or "pypi.org" in url
                    ):
                        return False
                    return True
            return True
        except Exception:
            return False

    @staticmethod
    def _fetch_pypi_version(dist_name: str) -> Optional[str]:
        """
        Fetch the latest version string for a distribution from PyPI.
        Returns None on failure.
        """
        try:
            req = urllib.request.Request(
                f"https://pypi.org/pypi/{dist_name}/json",
                headers={
                    "User-Agent": f"Gptcmd/{__version__}",
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if getattr(resp, "status", 200) not in (200, 203):
                    return None
                data = json.loads(resp.read().decode("utf-8"))
            ver = data.get("info", {}).get("version")
            return str(ver) if ver else None
        except Exception:
            return None

    def get_updatable_provider_packages(self) -> List[Tuple[str, str, str]]:
        """
        Return a list of (name, current_version, latest_version) tuples for
        provider packages with newer versions available on PyPI.
        """
        res: List[Tuple[str, str, str]] = []
        seen: Set[str] = set()
        for ep in self._iter_provider_entry_points():
            dist = getattr(ep, "dist", None)
            if dist is None:
                continue
            name = dist.metadata.get("Name", dist.name)
            if not name or name == "gptcmd" or name in seen:
                continue
            seen.add(name)
            if not self._is_updatable_distribution(dist):
                continue
            mine = dist.version
            theirs = self._fetch_pypi_version(name)
            if theirs and parse_version(mine) < parse_version(theirs):
                res.append((name, mine, theirs))
        return res

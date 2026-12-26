"""Compatibility shim: canonical module is agent_replay.cli."""
from agent_replay.cli import *  # noqa: F401,F403
from agent_replay import cli as _impl
import sys as _sys
_sys.modules[__name__] = _impl

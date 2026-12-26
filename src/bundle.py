"""Compatibility shim: canonical module is agent_replay.bundle."""
from agent_replay.bundle import *  # noqa: F401,F403
from agent_replay import bundle as _impl
import sys as _sys
_sys.modules[__name__] = _impl

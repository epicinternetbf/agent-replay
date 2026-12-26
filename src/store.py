"""Compatibility shim: canonical module is agent_replay.store."""
from agent_replay.store import *  # noqa: F401,F403
from agent_replay import store as _impl
import sys as _sys
_sys.modules[__name__] = _impl

"""Compatibility shim: canonical module is agent_replay.dashboard."""
from agent_replay.dashboard import *  # noqa: F401,F403
from agent_replay import dashboard as _impl
import sys as _sys
_sys.modules[__name__] = _impl

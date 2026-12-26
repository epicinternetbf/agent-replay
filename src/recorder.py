"""Compatibility shim: canonical module is agent_replay.recorder."""
from agent_replay.recorder import *  # noqa: F401,F403
from agent_replay import recorder as _impl
import sys as _sys
_sys.modules[__name__] = _impl

"""Compatibility shim: canonical module is agent_replay.replay."""
from agent_replay.replay import *  # noqa: F401,F403
from agent_replay import replay as _impl
import sys as _sys
_sys.modules[__name__] = _impl

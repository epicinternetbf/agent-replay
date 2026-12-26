"""Compatibility shim: canonical module is agent_replay.cost."""
from agent_replay.cost import *  # noqa: F401,F403
from agent_replay import cost as _impl
import sys as _sys
_sys.modules[__name__] = _impl

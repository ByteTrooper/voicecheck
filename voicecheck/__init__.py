"""voicecheck: deterministic evals for voice agents, as an MCP server.

Four things a transcript hides: which script the agent actually spoke, whether
the tool call carried the arguments the caller gave, whether the agent stopped
when the caller cut in, and how long the caller waited for the first word.
"""
from .checks import CHECKS, DEFAULTS, evaluate  # noqa: F401
from .trace import Trace, TraceError, load  # noqa: F401

__version__ = "0.2.0"

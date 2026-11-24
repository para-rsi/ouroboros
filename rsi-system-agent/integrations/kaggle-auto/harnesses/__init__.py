"""Pluggable HarnessPlugins for RSI native turns."""
from rsi_agent.harnesses.base import HarnessPlugin, load_harness
from rsi_agent.harnesses.claude import ClaudeHarness
from rsi_agent.harnesses.codex import CodexHarness
from rsi_agent.harnesses.thin_loop import ThinLoopHarness

__all__ = ['HarnessPlugin', 'CodexHarness', 'ClaudeHarness', 'ThinLoopHarness', 'load_harness']

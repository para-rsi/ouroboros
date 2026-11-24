"""Pluggable MCP ToolPlugins for RSI workspaces."""
from rsi_agent.tool_plugins.base import ToolPlugin, ToolPluginRegistry
from rsi_agent.tool_plugins.gpu_pool import GpuPoolToolPlugin
from rsi_agent.tool_plugins.mid_feedback import MidFeedbackToolPlugin
from rsi_agent.tool_plugins.public_research import PUBLIC_TOOLS, PublicResearchToolPlugin
from rsi_agent.tool_plugins.threelc import ThreeLCToolPlugin

__all__ = [
    'ToolPlugin',
    'ToolPluginRegistry',
    'PublicResearchToolPlugin',
    'GpuPoolToolPlugin',
    'ThreeLCToolPlugin',
    'MidFeedbackToolPlugin',
    'PUBLIC_TOOLS',
]

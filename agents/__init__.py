"""
Agentic Research Team for Gender Inequality Research.

This package contains the multi-agent system for conducting
comprehensive research on gender inequality in India.
"""

from .base_agent import BaseResearchAgent
from .orchestrator import ResearchOrchestrator

__all__ = ["BaseResearchAgent", "ResearchOrchestrator"]

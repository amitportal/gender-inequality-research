"""
Research Orchestrator

The central coordinator agent that manages the multi-agent research workflow,
delegates tasks to specialist agents, resolves conflicts, and synthesizes
outputs into coherent research products.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from pydantic import BaseModel, Field

from .base_agent import (
    AgentRole,
    BaseResearchAgent,
    Message,
    ResearchDomain,
    ResearchOutput,
)


class TaskStatus(str, Enum):
    """Status of a research task."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"


class TaskPriority(int, Enum):
    """Priority levels for research tasks."""
    LOW = 1
    MEDIUM = 5
    HIGH = 8
    CRITICAL = 10


class ResearchTask(BaseModel):
    """A discrete research task to be assigned to agents."""
    task_id: str
    title: str
    description: str
    domain: Optional[ResearchDomain] = None
    assigned_agents: List[AgentRole] = Field(default_factory=list)
    primary_agent: Optional[AgentRole] = None
    dependencies: List[str] = Field(default_factory=list)  # task_ids
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.MEDIUM
    created_at: datetime = Field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    outputs: List[ResearchOutput] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ResearchPhase(str, Enum):
    """High-level phases of the research project."""
    PLANNING = "planning"
    DATA_COLLECTION = "data_collection"
    ANALYSIS = "analysis"
    SYNTHESIS = "synthesis"
    DISSEMINATION = "dissemination"


class WorkflowState(BaseModel):
    """Current state of the research workflow."""
    current_phase: ResearchPhase = ResearchPhase.PLANNING
    active_tasks: List[str] = Field(default_factory=list)
    completed_tasks: List[str] = Field(default_factory=list)
    blocked_tasks: List[str] = Field(default_factory=list)
    agent_workloads: Dict[str, int] = Field(default_factory=dict)
    
    def get_agent_workload(self, role: AgentRole) -> int:
        """Get current workload for an agent."""
        return self.agent_workloads.get(role.value, 0)
    
    def increment_workload(self, role: AgentRole) -> None:
        """Increment agent workload."""
        self.agent_workloads[role.value] = self.agent_workloads.get(role.value, 0) + 1
    
    def decrement_workload(self, role: AgentRole) -> None:
        """Decrement agent workload."""
        current = self.agent_workloads.get(role.value, 0)
        self.agent_workloads[role.value] = max(0, current - 1)


class ResearchOrchestrator:
    """
    Central orchestrator for the multi-agent research system.
    
    Responsibilities:
    1. Task decomposition: Break high-level research goals into discrete tasks
    2. Task assignment: Match tasks to appropriate specialist agents
    3. Workflow management: Track dependencies and ensure ordered execution
    4. Conflict resolution: Mediate when agents disagree
    5. Synthesis: Combine outputs from multiple agents into coherent products
    """
    
    def __init__(
        self,
        agents: Optional[Dict[AgentRole, BaseResearchAgent]] = None,
        model_name: str = "gemini-2.0-flash-exp"
    ):
        self.agents = agents or {}
        self.model_name = model_name
        self.tasks: Dict[str, ResearchTask] = {}
        self.workflow_state = WorkflowState()
        self.message_bus: List[Message] = []
        self._task_counter = 0
    
    def register_agent(self, agent: BaseResearchAgent) -> None:
        """Register an agent with the orchestrator."""
        self.agents[agent.role] = agent
    
    def _generate_task_id(self) -> str:
        """Generate a unique task ID."""
        self._task_counter += 1
        return f"task_{self._task_counter:04d}"
    
    # =========================================================================
    # Task Decomposition
    # =========================================================================
    
    def decompose_research_goal(
        self,
        goal: str,
        domain: Optional[ResearchDomain] = None
    ) -> List[ResearchTask]:
        """
        Break a high-level research goal into discrete tasks.
        
        This is the core planning function that creates a task graph
        based on the research methodology.
        """
        tasks = []
        
        # Standard research workflow stages
        workflow_stages = [
            {
                "title": "Literature Review",
                "agents": [AgentRole.GENDER_RESEARCHER, AgentRole.POLITICAL_SCIENTIST],
                "primary": AgentRole.GENDER_RESEARCHER,
                "phase": ResearchPhase.PLANNING,
            },
            {
                "title": "Methodology Design",
                "agents": [AgentRole.METHODOLOGIST, AgentRole.ECONOMETRICIAN],
                "primary": AgentRole.METHODOLOGIST,
                "phase": ResearchPhase.PLANNING,
            },
            {
                "title": "Data Source Identification",
                "agents": [AgentRole.DATA_COLLECTOR],
                "primary": AgentRole.DATA_COLLECTOR,
                "phase": ResearchPhase.PLANNING,
            },
            {
                "title": "Survey Instrument Design",
                "agents": [AgentRole.SURVEY_DESIGNER, AgentRole.METHODOLOGIST],
                "primary": AgentRole.SURVEY_DESIGNER,
                "phase": ResearchPhase.PLANNING,
            },
            {
                "title": "Field Protocol Development",
                "agents": [AgentRole.FIELD_COORDINATOR, AgentRole.SURVEY_DESIGNER],
                "primary": AgentRole.FIELD_COORDINATOR,
                "phase": ResearchPhase.PLANNING,
            },
            {
                "title": "Secondary Data Ingestion",
                "agents": [AgentRole.DATA_COLLECTOR, AgentRole.DATA_SCIENTIST],
                "primary": AgentRole.DATA_COLLECTOR,
                "phase": ResearchPhase.DATA_COLLECTION,
            },
            {
                "title": "Data Analysis",
                "agents": [AgentRole.DATA_SCIENTIST, AgentRole.ECONOMETRICIAN],
                "primary": AgentRole.DATA_SCIENTIST,
                "phase": ResearchPhase.ANALYSIS,
            },
            {
                "title": "Findings Synthesis",
                "agents": [AgentRole.GENDER_RESEARCHER, AgentRole.POLITICAL_SCIENTIST, AgentRole.PHILOSOPHER],
                "primary": AgentRole.GENDER_RESEARCHER,
                "phase": ResearchPhase.SYNTHESIS,
            },
            {
                "title": "Critical Review",
                "agents": [AgentRole.CRITICAL_REVIEWER],
                "primary": AgentRole.CRITICAL_REVIEWER,
                "phase": ResearchPhase.SYNTHESIS,
            },
            {
                "title": "Report Writing",
                "agents": [AgentRole.REPORT_WRITER],
                "primary": AgentRole.REPORT_WRITER,
                "phase": ResearchPhase.DISSEMINATION,
            },
            {
                "title": "Visualization & Presentation",
                "agents": [AgentRole.PRESENTATION_SPECIALIST, AgentRole.DATA_SCIENTIST],
                "primary": AgentRole.PRESENTATION_SPECIALIST,
                "phase": ResearchPhase.DISSEMINATION,
            },
        ]
        
        prev_task_id = None
        for stage in workflow_stages:
            task_id = self._generate_task_id()
            task = ResearchTask(
                task_id=task_id,
                title=f"{stage['title']} - {goal[:50]}",
                description=f"Perform {stage['title'].lower()} for: {goal}",
                domain=domain,
                assigned_agents=stage["agents"],
                primary_agent=stage["primary"],
                dependencies=[prev_task_id] if prev_task_id else [],
                metadata={"phase": stage["phase"].value}
            )
            tasks.append(task)
            self.tasks[task_id] = task
            prev_task_id = task_id
        
        return tasks
    
    # =========================================================================
    # Task Assignment & Execution
    # =========================================================================
    
    def get_ready_tasks(self) -> List[ResearchTask]:
        """Get tasks that are ready to execute (dependencies met)."""
        ready = []
        for task in self.tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            
            # Check if all dependencies are completed
            deps_met = all(
                self.tasks.get(dep_id, ResearchTask(task_id="", title="", description="")).status == TaskStatus.COMPLETED
                for dep_id in task.dependencies
            )
            
            if deps_met:
                ready.append(task)
        
        # Sort by priority (descending)
        return sorted(ready, key=lambda t: -t.priority.value)
    
    async def execute_task(self, task: ResearchTask) -> ResearchOutput:
        """
        Execute a research task using assigned agents.
        
        The primary agent leads, with support from other assigned agents.
        """
        if task.primary_agent not in self.agents:
            raise ValueError(f"Primary agent {task.primary_agent} not registered")
        
        task.status = TaskStatus.IN_PROGRESS
        task.started_at = datetime.now()
        self.workflow_state.active_tasks.append(task.task_id)
        
        primary = self.agents[task.primary_agent]
        
        # Gather context from supporting agents
        context = {
            "domain": task.domain.value if task.domain else None,
            "prior_outputs": [
                self.tasks[dep_id].outputs
                for dep_id in task.dependencies
                if dep_id in self.tasks
            ],
        }
        
        # Execute with primary agent
        self.workflow_state.increment_workload(task.primary_agent)
        try:
            output = await primary.process_task(task.description, context)
            task.outputs.append(output)
            
            # If review required, route to critical reviewer
            if output.requires_review and AgentRole.CRITICAL_REVIEWER in self.agents:
                review_output = await self._request_review(output)
                task.outputs.append(review_output)
            
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            self.workflow_state.active_tasks.remove(task.task_id)
            self.workflow_state.completed_tasks.append(task.task_id)
            
            return output
            
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.metadata["error"] = str(e)
            raise
        finally:
            self.workflow_state.decrement_workload(task.primary_agent)
    
    async def _request_review(self, output: ResearchOutput) -> ResearchOutput:
        """Request critical review of an output."""
        reviewer = self.agents.get(AgentRole.CRITICAL_REVIEWER)
        if not reviewer:
            return output
        
        review_context = {
            "original_output": output.model_dump(),
            "review_focus": "methodological rigor and evidence support"
        }
        
        return await reviewer.process_task(
            f"Review the following research output: {output.findings}",
            review_context
        )
    
    # =========================================================================
    # Inter-Agent Communication
    # =========================================================================
    
    def route_message(self, message: Message) -> None:
        """Route a message to the appropriate agent."""
        if message.recipient in self.agents:
            self.agents[message.recipient].receive_message(message)
        self.message_bus.append(message)
    
    async def process_pending_messages(self) -> List[Message]:
        """Process all pending messages across agents."""
        responses = []
        for agent in self.agents.values():
            pending = agent.get_pending_messages()
            for msg in pending:
                response = await agent.respond_to_message(msg)
                if response:
                    responses.append(response)
                    self.route_message(response)
        return responses
    
    # =========================================================================
    # Synthesis & Reporting
    # =========================================================================
    
    def synthesize_outputs(
        self,
        task_ids: Optional[List[str]] = None,
        domain: Optional[ResearchDomain] = None
    ) -> Dict[str, Any]:
        """
        Synthesize outputs from multiple tasks into a coherent summary.
        
        Args:
            task_ids: Specific tasks to synthesize (default: all completed)
            domain: Filter by research domain
        
        Returns:
            Dictionary with synthesized findings, methodology notes, and metadata
        """
        if task_ids is None:
            task_ids = self.workflow_state.completed_tasks
        
        all_outputs = []
        for tid in task_ids:
            task = self.tasks.get(tid)
            if task is None:
                continue
            if domain and task.domain != domain:
                continue
            all_outputs.extend(task.outputs)
        
        return {
            "total_tasks": len(task_ids),
            "total_outputs": len(all_outputs),
            "domains_covered": list(set(
                self.tasks[tid].domain.value
                for tid in task_ids
                if self.tasks.get(tid) and self.tasks[tid].domain
            )),
            "findings": [o.findings for o in all_outputs],
            "data_references": list(set(
                ref for o in all_outputs for ref in o.data_references
            )),
            "average_confidence": (
                sum(o.confidence_level for o in all_outputs) / len(all_outputs)
                if all_outputs else 0
            ),
            "suggested_next_steps": list(set(
                step for o in all_outputs for step in o.suggested_next_steps
            )),
        }
    
    # =========================================================================
    # Workflow Control
    # =========================================================================
    
    async def run_workflow(
        self,
        goal: str,
        domain: Optional[ResearchDomain] = None,
        max_concurrent: int = 3
    ) -> Dict[str, Any]:
        """
        Run the complete research workflow for a goal.
        
        Args:
            goal: High-level research goal
            domain: Research domain to focus on
            max_concurrent: Maximum concurrent tasks
        
        Returns:
            Synthesized research outputs
        """
        # Decompose goal into tasks
        tasks = self.decompose_research_goal(goal, domain)
        
        # Execute tasks in dependency order
        while True:
            ready = self.get_ready_tasks()
            if not ready:
                # Check if we're done or blocked
                pending = [t for t in self.tasks.values() if t.status == TaskStatus.PENDING]
                if not pending:
                    break
                # Still waiting for dependencies
                await asyncio.sleep(0.1)
                continue
            
            # Execute up to max_concurrent tasks
            batch = ready[:max_concurrent]
            await asyncio.gather(*[self.execute_task(t) for t in batch])
        
        return self.synthesize_outputs()
    
    def get_workflow_status(self) -> Dict[str, Any]:
        """Get current workflow status summary."""
        return {
            "current_phase": self.workflow_state.current_phase.value,
            "total_tasks": len(self.tasks),
            "completed": len(self.workflow_state.completed_tasks),
            "active": len(self.workflow_state.active_tasks),
            "blocked": len(self.workflow_state.blocked_tasks),
            "pending": len([
                t for t in self.tasks.values()
                if t.status == TaskStatus.PENDING
            ]),
            "agent_workloads": self.workflow_state.agent_workloads,
        }
    
    def __repr__(self) -> str:
        return f"<ResearchOrchestrator(agents={len(self.agents)}, tasks={len(self.tasks)})>"

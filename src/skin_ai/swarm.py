"""Shared context primitives for multi-agent swarm coordination."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class SubTask:
    subtask_id: str
    agent_id: str
    type: str
    description: str


@dataclass(frozen=True)
class AgentContribution:
    agent_id: str
    subtask_id: str
    result: dict[str, Any]




@dataclass
class SharedContext:
    """Shared state where worker agents publish swarm contributions."""

    question: str
    subtasks: dict[str, SubTask] = field(default_factory=dict)
    agent_contributions: dict[str, list[AgentContribution]] = field(default_factory=dict)
    timeout_occurred: bool = False
    _lock: Any = field(default_factory=Lock, init=False, repr=False)

    def assign_subtask(self, agent_id: str, task_type: str, description: str) -> SubTask:
        subtask = SubTask(
            subtask_id=str(uuid4()),
            agent_id=agent_id,
            type=task_type,
            description=description,
        )
        with self._lock:
            self.subtasks[subtask.subtask_id] = subtask
        return subtask

    def add_contribution(
        self,
        agent_id: str,
        subtask_id: str,
        result: dict[str, Any],
    ) -> None:
        contribution = AgentContribution(
            agent_id=agent_id,
            subtask_id=subtask_id,
            result=result,
        )
        with self._lock:
            self.agent_contributions.setdefault(agent_id, []).append(contribution)

    def get_subtask(self, subtask_id: str) -> SubTask | None:
        with self._lock:
            return self.subtasks.get(subtask_id)

    def contributions_markdown(self) -> str:
        with self._lock:
            subtasks = dict(self.subtasks)
            agent_contributions = {
                agent_id: list(contributions)
                for agent_id, contributions in self.agent_contributions.items()
            }
        if not agent_contributions:
            return "No agent contributions were recorded."
        sections = []
        for agent_id, contributions in agent_contributions.items():
            for contribution in contributions:
                subtask = subtasks.get(contribution.subtask_id)
                task_type = subtask.type if subtask is not None else "unknown"
                answer = contribution.result.get("answer", "")
                sections.append(f"### {agent_id}\n- Task: {task_type}\n- Result: {answer}")
        return "\n".join(sections)

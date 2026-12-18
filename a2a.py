"""
Lab 3.3 — solution/a2a.py
==========================
Reference implementation of the A2A message schema and broker.

About A2A in this course
------------------------
This module is a simplified version of the Agent2Agent (A2A) protocol, built
specifically for this course: an in-process broker and a five-field message.
The official A2A protocol (Linux Foundation A2A project) adds Agent Cards
for discovery, JSON-RPC over HTTP, a task lifecycle, streaming and
authentication. See https://a2a-protocol.org/latest/specification/
"""

import asyncio
import uuid
from dataclasses import dataclass, field

VALID_AGENTS = {"coder", "qa"}
VALID_INTENTS = {"review_request", "fix_instruction", "approved"}


@dataclass
class Message:
    sender:         str
    receiver:       str
    intent:         str
    payload:        dict
    correlation_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self) -> None:
        if self.sender not in VALID_AGENTS:
            raise ValueError(
                f"Invalid sender '{self.sender}'. Must be one of {VALID_AGENTS}."
            )
        if self.receiver not in VALID_AGENTS:
            raise ValueError(
                f"Invalid receiver '{self.receiver}'. Must be one of {VALID_AGENTS}."
            )
        if self.intent not in VALID_INTENTS:
            raise ValueError(
                f"Invalid intent '{self.intent}'. Must be one of {VALID_INTENTS}."
            )
        if self.sender == self.receiver:
            raise ValueError(
                f"sender and receiver must differ, got '{self.sender}' for both."
            )


class Broker:
    """In-process async message router with one queue per agent."""

    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue] = {
            name: asyncio.Queue() for name in VALID_AGENTS
        }

    async def send(self, message: Message) -> None:
        """Put message on the receiver's queue."""
        if message.receiver not in self._queues:
            raise ValueError(f"Unknown receiver '{message.receiver}'.")
        await self._queues[message.receiver].put(message)

    async def receive(self, agent_name: str) -> Message:
        """Get the next message from agent_name's queue."""
        if agent_name not in self._queues:
            raise ValueError(f"Unknown agent '{agent_name}'.")
        return await self._queues[agent_name].get()

"""Strict Pydantic v2 schemas for the action protocol and local API."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class FinalAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["final"]
    text: str = Field(min_length=1, max_length=12000)


class ToolAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["tool"]
    name: str = Field(min_length=1, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)


class PlanAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["plan"]
    steps: list[str] = Field(min_length=1, max_length=8)


class UserMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: Optional[str] = Field(default=None, max_length=100)
    text: str = Field(min_length=1, max_length=12000)


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Optional[str] = Field(default="New conversation", min_length=1, max_length=160)


class MemoryCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=1000)
    expires_at: Optional[str] = Field(default=None, max_length=40)


class MemoryUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: Optional[str] = Field(default=None, min_length=1, max_length=80)
    value: Optional[str] = Field(default=None, min_length=1, max_length=1000)
    expires_at: Optional[str] = Field(default=None, max_length=40)


class ActionApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    payload_sha256: str = Field(min_length=64, max_length=64)


class CalculatorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(min_length=1, max_length=120)


class LocalSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=4, ge=1, le=10)


class ReadDocumentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_id: str = Field(min_length=1, max_length=100)
    max_chars: int = Field(default=2000, ge=100, le=6000)


class ListDocumentsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SaveNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=4000)

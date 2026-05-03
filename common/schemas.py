"""Pydantic schemas shared between services."""
from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class Video(BaseModel):
    video_id: str
    title: str
    description: Optional[str] = None
    channel_id: str
    channel_title: Optional[str] = None
    duration_sec: Optional[int] = None
    view_count: int = 0
    like_count: int = 0
    tags: list[str] = Field(default_factory=list)
    category: Optional[str] = None


class Candidate(BaseModel):
    """A retrieved candidate flowing through the funnel."""
    video_id: str
    retrieval_score: float
    l1_score: Optional[float] = None
    l2_score: Optional[float] = None
    # Per-task L2 outputs (for debugging and downstream blending)
    p_click: Optional[float] = None
    e_watch: Optional[float] = None
    p_like: Optional[float] = None


class RecommendationRequest(BaseModel):
    user_id: str
    request_id: str
    n: int = 20
    experiment_id: Optional[str] = None


class RecommendationResponse(BaseModel):
    request_id: str
    user_id: str
    experiment_arm: str
    items: list[Candidate]
    timing_ms: dict[str, float]


# --- Event schemas (Kafka) ---

class ImpressionEvent(BaseModel):
    user_id: str
    request_id: str
    video_id: str
    position: int
    experiment_arm: str
    ts: datetime = Field(default_factory=datetime.utcnow)


class ClickEvent(BaseModel):
    user_id: str
    request_id: str
    video_id: str
    position: int
    experiment_arm: str
    ts: datetime = Field(default_factory=datetime.utcnow)


class WatchEvent(BaseModel):
    user_id: str
    request_id: str
    video_id: str
    watch_seconds: float
    completion_pct: float
    experiment_arm: str
    ts: datetime = Field(default_factory=datetime.utcnow)


class LikeEvent(BaseModel):
    user_id: str
    request_id: str
    video_id: str
    experiment_arm: str
    ts: datetime = Field(default_factory=datetime.utcnow)

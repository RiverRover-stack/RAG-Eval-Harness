"""Shared pydantic models used across ingestion modules."""

from pydantic import BaseModel


class DiscussionQA(BaseModel):
    """One accepted-answer Q&A pair pulled from GitHub Discussions via GraphQL."""

    discussion_id: str
    title: str
    question_body: str
    answer_body: str
    url: str
    category: str | None = None

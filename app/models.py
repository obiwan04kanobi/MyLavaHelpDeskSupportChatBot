# app/models.py
from pydantic import BaseModel
from typing import List, Dict, Any

class ChatRequest(BaseModel):
    query: str
    session_id: str
    # The history will be a list of previous messages
    history: List[Dict[str, Any]] = []

class ChatResponse(BaseModel):
    answer: str
    # We'll send the updated history back to the frontend
    history: List[Dict[str, Any]]

# ... keep FeedbackRequest, FeedbackResponse, and SyncResponse the same
class FeedbackRequest(BaseModel):
    query: str
    resolution: str
    is_resolved: bool

class FeedbackResponse(BaseModel):
    status: str
    message: str

class SyncResponse(BaseModel):
    status: str
    message: str
    records_found: int
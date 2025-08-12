from pydantic import BaseModel, Field
from typing import List, Any, Optional


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)

class ToolLog(BaseModel):
    name: str
    args: Any
    output: Any

class AskResponse(BaseModel):
    answer: str
    tool_calls: List[ToolLog]
    messages: Optional[list] = None  # raw chat for debugging

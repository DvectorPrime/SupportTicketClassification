from pydantic import BaseModel, Field
from typing import Optional, Literal


class ModelResponse(BaseModel):
    reasoning: str
    category: Literal['billing', 'security', 'bug_report', 'feature_request', 'not-known']
    severity: Literal['low', 'medium', 'critical', 'high']
    order_id: Optional[str] = None
    evidence_quote: str
    confidence: float = Field(..., ge=0, le=1)

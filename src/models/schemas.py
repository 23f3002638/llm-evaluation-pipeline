# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pydantic import BaseModel, Field # field_validator is not needed here anymore
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum

class Role(str, Enum):
    USER = "User"
    AI = "AI/Chatbot"

class ConversationTurn(BaseModel):
    turn: int
    sender_id: int
    role: Role
    message: str
    created_at: datetime

class ChatConversation(BaseModel):
    chat_id: int
    user_id: int
    conversation_turns: List[ConversationTurn]

class VectorData(BaseModel):
    # ID is now an integer, as it was fixed in the input JSON (38488 vs "38488,...")
    id: int 
    # source_url is Optional[str] to handle nulls in the input data
    source_url: Optional[str] = None 
    text: str
    tokens: int
    created_at: datetime
    score: Optional[float] = None

class ContextVectors(BaseModel):
    status: str
    status_code: int
    message: str
    data: Dict[str, Any]
    
    @property
    def vector_data(self) -> List[VectorData]:
        vector_list = []
        if "vector_data" in self.data:
            for v in self.data["vector_data"]:
                vector_list.append(VectorData(**v))
        return vector_list

class RelevanceScore(BaseModel):
    keyword_overlap: float = Field(ge=0, le=100)
    semantic_similarity: float = Field(ge=0, le=100)
    topic_coverage: float = Field(ge=0, le=100)
    completeness: float = Field(ge=0, le=100)
    overall_score: float = Field(ge=0, le=100)
    reasoning: str

class HallucinationScore(BaseModel):
    factual_accuracy: float = Field(ge=0, le=100)
    claim_support: float = Field(ge=0, le=100)
    citation_coverage: float = Field(ge=0, le=100)
    overall_score: float = Field(ge=0, le=100)
    hallucinated_claims: List[str]
    reasoning: str

class LatencyCostMetrics(BaseModel):
    response_time_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    cost_per_token: float
    efficiency_score: float = Field(ge=0, le=100)

class EvaluationResult(BaseModel):
    chat_id: int
    evaluation_id: str
    timestamp: datetime
    ai_response: str
    context_vectors: List[str] # <--- This REQUIRES strings!
    
    relevance: RelevanceScore
    hallucination: HallucinationScore
    latency_cost: LatencyCostMetrics
    
    overall_score: float = Field(ge=0, le=100)
    status: str
    recommendations: List[str]
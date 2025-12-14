# -*- coding: utf-8 -*-
import sys
from pathlib import Path
# Correct import path logic
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent)) 

import uuid
from datetime import datetime
from typing import List, Optional
import time

from src.models.schemas import (
    ChatConversation, ContextVectors, EvaluationResult, RelevanceScore, HallucinationScore, LatencyCostMetrics
)
from src.evaluators.relevance_evaluator import RelevanceEvaluator
from src.evaluators.hallucination_evaluator import HallucinationEvaluator
from src.evaluators.latency_cost_evaluator import LatencyCostEvaluator
from config.logger_config import setup_logger
from config.settings import settings

logger = setup_logger(__name__)

class LLMEvaluationPipeline:
    def __init__(self):
        self.relevance_evaluator = RelevanceEvaluator()
        self.hallucination_evaluator = HallucinationEvaluator()
        self.cost_evaluator = LatencyCostEvaluator()
    
    def evaluate(self,
                 chat_data: ChatConversation,
                 context_data: ContextVectors,
                 response_time_ms: Optional[float] = None) -> EvaluationResult:
        """Main evaluation pipeline"""
        start_time = time.time()
        
        try:
            ai_response = self._extract_ai_response(chat_data)
            user_query = self._extract_user_query(chat_data)
            context_texts = self._extract_context_texts(context_data)
            
            if response_time_ms is None:
                response_time_ms = (time.time() - start_time) * 1000
            
            logger.info(f"Evaluating chat {chat_data.chat_id}")
            
            relevance_result = self.relevance_evaluator.evaluate(user_query, ai_response, context_texts)
            hallucination_result = self.hallucination_evaluator.evaluate(ai_response, context_texts)
            
            input_tokens = self.cost_evaluator.estimate_tokens(user_query)
            output_tokens = self.cost_evaluator.estimate_tokens(ai_response)
            
            cost_result = self.cost_evaluator.evaluate(response_time_ms, input_tokens, output_tokens)
            
            relevance = RelevanceScore(**relevance_result)
            hallucination = HallucinationScore(**hallucination_result)
            latency_cost = LatencyCostMetrics(**cost_result)
            
            overall_score = (
                relevance.overall_score * 0.40 +
                hallucination.overall_score * 0.40 +
                latency_cost.efficiency_score * 0.20
            )
            
            status = "pass" if overall_score >= 70 else "fail"
            
            recommendations = self._generate_recommendations(relevance, hallucination, latency_cost)
            
            result = EvaluationResult(
                chat_id=chat_data.chat_id,
                evaluation_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                ai_response=ai_response,
                # FIX: Convert integer IDs to strings to satisfy the List[str] requirement
                context_vectors=[str(v.id) for v in context_data.vector_data], 
                relevance=relevance,
                hallucination=hallucination,
                latency_cost=latency_cost,
                overall_score=round(overall_score, 2),
                status=status,
                recommendations=recommendations
            )
            
            logger.info(f"Evaluation complete. Score: {overall_score:.2f}, Status: {status}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error evaluating chat {chat_data.chat_id}: {e}", exc_info=True)
            raise
    
    def _extract_ai_response(self, chat_data: ChatConversation) -> str:
        """Extract the last AI message"""
        for turn in reversed(chat_data.conversation_turns):
            if turn.role.value == "AI/Chatbot":
                return turn.message
        return ""
    
    def _extract_user_query(self, chat_data: ChatConversation) -> str:
        """Extract the last user message"""
        for turn in reversed(chat_data.conversation_turns):
            if turn.role.value == "User":
                return turn.message
        return ""
    
    def _extract_context_texts(self, context_data: ContextVectors) -> List[str]:
        """Extract context texts from vector data"""
        return [v.text for v in context_data.vector_data]
    
    def _generate_recommendations(self, relevance: RelevanceScore,
                                     hallucination: HallucinationScore,
                                     latency: LatencyCostMetrics) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        if relevance.overall_score < 70:
            recommendations.append("Improve response relevance to user query")
        
        if hallucination.overall_score < 70:
            recommendations.append("Verify claims against context documents")
        
        if latency.response_time_ms > settings.MAX_LATENCY_MS:
            recommendations.append("Optimize for faster response times")
        
        if latency.estimated_cost_usd > 0.01:
            recommendations.append("Consider token optimization techniques")
        
        if not recommendations:
            recommendations.append("Response meets quality standards")
        
        return recommendations
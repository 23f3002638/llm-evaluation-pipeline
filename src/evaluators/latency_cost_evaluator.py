# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class LatencyCostEvaluator:
    def __init__(self):
        self.input_cost_per_1k = settings.OPENAI_COST_PER_1K_INPUT / 1000
        self.output_cost_per_1k = settings.OPENAI_COST_PER_1K_OUTPUT / 1000
    
    def evaluate(self, response_time_ms: float, input_tokens: int, output_tokens: int) -> dict:
        """Evaluate latency and cost metrics"""
        
        total_tokens = input_tokens + output_tokens
        
        input_cost = (input_tokens / 1000) * settings.OPENAI_COST_PER_1K_INPUT
        output_cost = (output_tokens / 1000) * settings.OPENAI_COST_PER_1K_OUTPUT
        total_cost = input_cost + output_cost
        
        cost_per_token = total_cost / max(total_tokens, 1)
        
        efficiency = self._calculate_efficiency(response_time_ms, total_cost)
        
        return {
            'response_time_ms': round(response_time_ms, 2),
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'total_tokens': total_tokens,
            'estimated_cost_usd': round(total_cost, 6),
            'cost_per_token': round(cost_per_token, 8),
            'efficiency_score': round(efficiency, 2)
        }
    
    def _calculate_efficiency(self, latency_ms: float, cost_usd: float) -> float:
        """Calculate efficiency score (0-100)"""
        latency_score = max(0, 100 - (latency_ms / 50))
        cost_score = max(0, 100 - (cost_usd * 10000))
        efficiency = (latency_score * 0.6) + (cost_score * 0.4)
        
        return min(100, max(0, efficiency))
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count using simple heuristic"""
        return max(1, len(text) // 4)

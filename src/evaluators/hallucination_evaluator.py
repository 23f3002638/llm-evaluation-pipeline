# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import re
from typing import List
from difflib import SequenceMatcher
import logging

logger = logging.getLogger(__name__)

class HallucinationEvaluator:
    def __init__(self):
        self.min_claim_length = 10
    
    def evaluate(self, ai_response: str, context_vectors: List[str]) -> dict:
        """Evaluate hallucinations in AI response"""
        context_text = " ".join(context_vectors)
        
        claims = self._extract_claims(ai_response)
        
        verified_claims = 0
        hallucinated_claims = []
        
        for claim in claims:
            if self._verify_claim(claim, context_text):
                verified_claims += 1
            else:
                hallucinated_claims.append(claim)
        
        factual_accuracy = self._calculate_factual_accuracy(verified_claims, len(claims))
        claim_support = self._calculate_claim_support(claims, context_text)
        citation_coverage = self._calculate_citation_coverage(ai_response, context_vectors)
        
        overall_score = (
            factual_accuracy * 0.5 +
            claim_support * 0.3 +
            citation_coverage * 0.2
        )
        
        reasoning = self._generate_reasoning(verified_claims, len(claims), hallucinated_claims)
        
        return {
            'factual_accuracy': round(factual_accuracy, 2),
            'claim_support': round(claim_support, 2),
            'citation_coverage': round(citation_coverage, 2),
            'overall_score': round(overall_score, 2),
            'hallucinated_claims': hallucinated_claims[:5],
            'reasoning': reasoning
        }
    
    def _extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from response"""
        sentences = re.split(r'[.!?]+', text)
        
        claims = []
        for sentence in sentences:
            sentence = sentence.strip()
            word_count = len(sentence.split())
            
            if word_count >= self.min_claim_length:
                claims.append(sentence)
        
        return claims[:10]
    
    def _verify_claim(self, claim: str, context: str) -> bool:
        """Verify if claim is supported by context"""
        claim_words = set(claim.lower().split())
        context_words = set(context.lower().split())
        
        overlap = len(claim_words.intersection(context_words))
        overlap_ratio = overlap / max(len(claim_words), 1)
        
        return overlap_ratio >= 0.4
    
    def _calculate_factual_accuracy(self, verified: int, total: int) -> float:
        """Calculate percentage of verified claims"""
        if total == 0:
            return 100.0
        return (verified / total) * 100
    
    def _calculate_claim_support(self, claims: List[str], context: str) -> float:
        """Measure how well claims are supported by context"""
        if not claims:
            return 100.0
        
        total_support = 0
        for claim in claims:
            similarity = self._calculate_similarity(claim, context)
            total_support += similarity
        
        avg_support = (total_support / len(claims)) * 100
        return min(100, avg_support)
    
    def _calculate_similarity(self, claim: str, context: str) -> float:
        """Calculate similarity between claim and context"""
        matcher = SequenceMatcher(None, claim.lower(), context.lower())
        return matcher.ratio()
    
    def _calculate_citation_coverage(self, response: str, context_urls: List[str]) -> float:
        """Check if response cites context sources"""
        url_pattern = r'https?://[^\s)]+'
        urls_in_response = re.findall(url_pattern, response)
        
        if not context_urls:
            return 100.0
        
        citation_count = len(urls_in_response)
        coverage = min(100, (citation_count / len(context_urls)) * 100)
        
        return coverage
    
    def _generate_reasoning(self, verified: int, total: int, hallucinated: List[str]) -> str:
        """Generate reasoning for hallucination score"""
        if total == 0:
            return "No verifiable claims found in response"
        
        accuracy_pct = (verified / total) * 100
        
        if accuracy_pct == 100:
            return "All claims are supported by context"
        elif accuracy_pct >= 80:
            return f"{verified}/{total} claims verified, minor issues detected"
        elif accuracy_pct >= 60:
            return f"{verified}/{total} claims verified, {len(hallucinated)} potential hallucinations"
        else:
            return f"Only {verified}/{total} claims verified, significant hallucinations detected"

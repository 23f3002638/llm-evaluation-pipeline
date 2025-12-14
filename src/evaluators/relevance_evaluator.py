# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import re
from typing import List, Set
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import logging

logger = logging.getLogger(__name__)

class RelevanceEvaluator:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    
    def evaluate(self, user_query: str, ai_response: str, context: List[str]) -> dict:
        """Evaluate relevance of AI response"""
        context_text = " ".join(context)
        
        keyword_overlap = self._calculate_keyword_overlap(user_query, ai_response)
        semantic_similarity = self._calculate_semantic_similarity(user_query, ai_response)
        topic_coverage = self._calculate_topic_coverage(user_query, ai_response, context_text)
        completeness = self._calculate_completeness(ai_response, user_query)
        
        weights = {'keyword_overlap': 0.20, 'semantic_similarity': 0.35, 'topic_coverage': 0.25, 'completeness': 0.20}
        
        overall_score = (
            keyword_overlap * weights['keyword_overlap'] +
            semantic_similarity * weights['semantic_similarity'] +
            topic_coverage * weights['topic_coverage'] +
            completeness * weights['completeness']
        )
        
        reasoning = self._generate_reasoning(keyword_overlap, semantic_similarity, topic_coverage, completeness)
        
        return {
            'keyword_overlap': round(keyword_overlap, 2),
            'semantic_similarity': round(semantic_similarity, 2),
            'topic_coverage': round(topic_coverage, 2),
            'completeness': round(completeness, 2),
            'overall_score': round(overall_score, 2),
            'reasoning': reasoning
        }
    
    def _calculate_keyword_overlap(self, query: str, response: str) -> float:
        """Calculate percentage of query keywords in response"""
        query_words = set(word_tokenize(query.lower())) - self.stop_words
        response_words = set(word_tokenize(response.lower())) - self.stop_words
        
        if not query_words:
            return 100.0
        
        overlap = len(query_words.intersection(response_words))
        overlap_percentage = (overlap / len(query_words)) * 100
        
        return min(100, overlap_percentage)
    
    def _calculate_semantic_similarity(self, query: str, response: str) -> float:
        """Calculate semantic similarity using TF-IDF + cosine"""
        try:
            documents = [query, response]
            tfidf_matrix = self.vectorizer.fit_transform(documents)
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return min(100, similarity * 100)
        except Exception as e:
            logger.error(f"Error calculating semantic similarity: {e}")
            return 50.0
    
    def _calculate_topic_coverage(self, query: str, response: str, context: str) -> float:
        """Measure how well response covers query topics from context"""
        query_tokens = set(word_tokenize(query.lower())) - self.stop_words
        response_tokens = set(word_tokenize(response.lower())) - self.stop_words
        context_tokens = set(word_tokenize(context.lower())) - self.stop_words
        
        covered = len(response_tokens.intersection(context_tokens))
        total_response_tokens = len(response_tokens)
        
        if total_response_tokens == 0:
            return 0.0
        
        coverage = (covered / total_response_tokens) * 100
        return min(100, coverage)
    
    def _calculate_completeness(self, response: str, query: str) -> float:
        """Measure response completeness (length, detail level)"""
        response_word_count = len(response.split())
        query_word_count = len(query.split())
        ratio = response_word_count / max(query_word_count, 1)
        
        if ratio < 1:
            completeness = ratio * 50
        elif ratio < 7:
            completeness = 50 + ((ratio - 1) / 6) * 50
        elif ratio < 15:
            completeness = 100 - ((ratio - 7) / 8) * 30
        else:
            completeness = 70
        
        return max(0, min(100, completeness))
    
    def _generate_reasoning(self, keyword: float, semantic: float, topic: float, complete: float) -> str:
        """Generate human-readable reasoning"""
        reasons = []
        
        if keyword < 40:
            reasons.append("Low keyword overlap with query")
        if semantic < 40:
            reasons.append("Low semantic similarity to query")
        if topic < 40:
            reasons.append("Limited topic coverage from context")
        if complete < 40:
            reasons.append("Response seems incomplete or too brief")
        
        if not reasons:
            reasons.append("Response adequately addresses user query")
        
        return "; ".join(reasons)

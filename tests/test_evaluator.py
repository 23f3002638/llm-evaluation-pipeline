import pytest
from src.evaluators.relevance_evaluator import RelevanceEvaluator
from src.evaluators.hallucination_evaluator import HallucinationEvaluator
from src.evaluators.latency_cost_evaluator import LatencyCostEvaluator

def test_relevance_evaluator():
    evaluator = RelevanceEvaluator()
    result = evaluator.evaluate(
        "What is the hotel cost?",
        "Hotels cost Rs 800 per night.",
        ["Hotels Near Clinic costs Rs 800 per night"]
    )
    assert 'overall_score' in result
    assert 0 <= result['overall_score'] <= 100
    assert 'reasoning' in result

def test_hallucination_evaluator():
    evaluator = HallucinationEvaluator()
    result = evaluator.evaluate(
        "Rooms at clinic cost Rs 800 per night.",
        ["Hotels Near Clinic... Rs 800 per night"]
    )
    assert 'overall_score' in result
    assert 0 <= result['overall_score'] <= 100
    assert 'hallucinated_claims' in result

def test_cost_evaluator():
    evaluator = LatencyCostEvaluator()
    result = evaluator.evaluate(245.3, 150, 300)
    assert result['response_time_ms'] == 245.3
    assert result['total_tokens'] == 450
    assert result['estimated_cost_usd'] > 0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# -*- coding: utf-8 -*-
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
from argparse import ArgumentParser

from src.core.evaluator import LLMEvaluationPipeline
from src.utils.file_handler import FileHandler
from config.logger_config import setup_logger

logger = setup_logger(__name__)

def main():
    parser = ArgumentParser(description="Evaluate LLM responses")
    parser.add_argument("--chat-file", required=True, help="Path to chat conversation JSON")
    parser.add_argument("--context-file", required=True, help="Path to context vectors JSON")
    parser.add_argument("--output-dir", default="data/results", help="Output directory")
    parser.add_argument("--latency-ms", type=float, help="Optional response latency in ms")
    
    args = parser.parse_args()
    
    logger.info(f"Loading chat from {args.chat_file}")
    chat_data = FileHandler.load_chat_conversation(Path(args.chat_file))
    
    logger.info(f"Loading context from {args.context_file}")
    context_data = FileHandler.load_context_vectors(Path(args.context_file))
    
    pipeline = LLMEvaluationPipeline()
    result = pipeline.evaluate(chat_data, context_data, args.latency_ms)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result_dict = result.model_dump(mode='json')
    output_file = FileHandler.save_evaluation_result(result_dict, output_dir)
    
    print("\n" + "="*60)
    print(f"EVALUATION SUMMARY")
    print("="*60)
    print(f"Chat ID: {result.chat_id}")
    print(f"Evaluation ID: {result.evaluation_id}")
    print(f"\nRELEVANCE: {result.relevance.overall_score}/100")
    print(f"HALLUCINATION: {result.hallucination.overall_score}/100")
    print(f"EFFICIENCY: {result.latency_cost.efficiency_score}/100")
    print(f"\nOVERALL SCORE: {result.overall_score}/100")
    print(f"STATUS: {result.status.upper()}")
    print(f"\nRecommendations:")
    for rec in result.recommendations:
        print(f"  • {rec}")
    print(f"\nResult saved to: {output_file}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()

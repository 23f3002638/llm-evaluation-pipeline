# LLM Evaluation Pipeline

A robust, modular pipeline designed to evaluate the reliability, relevance, and factual accuracy of Large Language Model (LLM) responses against provided context in real time.

## Quick Start

### Prerequisites

- Python 3.10+ (Python 3.11 recommended)
- C++ Build Tools (Windows only)
  Required for compiling scientific libraries like numpy and scikit-learn.
  Install Visual Studio Build Tools with the "Desktop development with C++" workload.

### Installation

Clone the repository and set up the environment:

git clone <YOUR_REPO_URL>
cd llm-evaluation-pipeline

Create and activate a virtual environment:

python -m venv .venv
.\.venv\Scripts\activate   (Windows)
source .venv/bin/activate (Linux / Mac)

Install dependencies:

pip install -r requirements.txt

Download required NLTK data:

python -m nltk.downloader punkt stopwords

## Usage

Run the evaluation pipeline by providing a chat conversation JSON file and a context vectors JSON file:

python scripts/run_evaluation.py --chat-file data/sample_inputs/sample-chat-conversation-01.json --context-file data/sample_inputs/sample_context_vectors-01.json --output-dir data/results

Output:
- Evaluation results are saved as structured JSON files in the data/results directory
- A concise evaluation summary is printed to the console

## Architecture

The system follows a Validator to Evaluator modular architecture designed for extensibility and scale.

Data Ingestion and Validation (src/models):
- Uses Pydantic for strict schema validation
- Handles malformed or missing data gracefully
- Prevents silent runtime failures

Core Orchestrator (src/core):
- Controls pipeline execution flow
- Extracts user queries and LLM responses from chat history
- Aggregates evaluator outputs into a unified report

Evaluator Modules (src/evaluators):
Each evaluator is isolated and independently extensible.

RelevanceEvaluator:
- TF-IDF vectorization
- Cosine similarity for semantic overlap

HallucinationEvaluator:
- Verifies claims against provided context
- Flags unsupported or fabricated statements using RAG-style validation

LatencyCostEvaluator:
- Estimates token usage
- Computes approximate API cost
- Tracks response latency

Reporting:
- Machine-readable JSON reports
- Human-readable console summaries
- Designed for downstream analytics and dashboards

## Design Decisions

Modular Strategy Pattern:
Each evaluator is implemented as an independent strategy. This allows replacing simple algorithms like TF-IDF with advanced techniques such as embeddings or LLM-based judges without changing the core pipeline.

Strict Type Validation:
Pydantic ensures early detection of invalid inputs, clear error boundaries, and reliable evaluation logic.

Stateless Processing:
Each evaluation run is independent, enabling safe parallel execution and making the system suitable for distributed environments.

## Scalability Strategy

Planned optimizations for high-volume evaluation workloads:

Async I/O:
- Convert file and evaluation steps to asyncio
- Handle thousands of concurrent evaluations per node

Vector and Embedding Caching:
- Use Redis to cache frequently used context vectors
- Reduce recomputation and CPU load

Message Queue Integration:
- Kafka or RabbitMQ for buffering evaluations
- Smooth traffic spikes and enable horizontal scaling

Tiered Evaluation Strategy:
Tier 1 (Real-time): Regex and keyword heuristics for immediate flags
Tier 2 (Async): Lightweight NLP such as TF-IDF and similarity scoring
Tier 3 (Audit): Expensive LLM-based evaluation triggered only for low-confidence cases

## Project Structure

├── config/             Configuration and logging
├── data/               Sample inputs and evaluation results
├── logs/               Runtime logs
├── notebooks/          Experimental analysis
├── scripts/            CLI entry points
├── src/
│   ├── api/            Optional API layer
│   ├── core/           Evaluation pipeline orchestrator
│   ├── evaluators/     Relevance, hallucination, and cost evaluators
│   ├── models/         Pydantic schemas
│   └── utils/          File handling utilities
├── tests/              Unit tests
├── .env
├── requirements.txt
└── README.md

## Use Cases

- LLM response quality monitoring
- RAG hallucination detection
- AI evaluation benchmarking
- Model reliability audits
- Research and experimentation

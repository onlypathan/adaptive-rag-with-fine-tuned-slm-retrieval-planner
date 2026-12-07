<h1 align="center">Adaptive RAG with a Fine-Tuned SLM Retrieval Planner</h1>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-C99A00?style=flat-square&logo=huggingface&logoColor=white">
  <img alt="Qwen2.5" src="https://img.shields.io/badge/Qwen2.5-7952B3?style=flat-square">
  <img alt="RAG" src="https://img.shields.io/badge/RAG-168579?style=flat-square">
  <img alt="QLoRA" src="https://img.shields.io/badge/QLoRA-673AB7?style=flat-square">
  <img alt="Weaviate" src="https://img.shields.io/badge/Weaviate-00897B?style=flat-square">
  <img alt="BM25" src="https://img.shields.io/badge/BM25-486581?style=flat-square">
  <img alt="Semantic Search" src="https://img.shields.io/badge/Semantic_Search-006699?style=flat-square">
  <img alt="Cross-Encoder" src="https://img.shields.io/badge/Cross--Encoder-34495E?style=flat-square">
  <img alt="Sentence Transformers" src="https://img.shields.io/badge/Sentence_Transformers-E25A1C?style=flat-square">
  <img alt="Apache Parquet" src="https://img.shields.io/badge/Apache_Parquet-1685B5?style=flat-square&logo=apacheparquet&logoColor=white">
  <img alt="NLP" src="https://img.shields.io/badge/NLP-00796B?style=flat-square">
  <img alt="Multi-Hop QA" src="https://img.shields.io/badge/Multi--Hop_QA-189FDD?style=flat-square">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="Slurm" src="https://img.shields.io/badge/Slurm-2C3E50?style=flat-square">
  <img src="https://img.shields.io/badge/SQuAD-00599C?style=flat-square">
<img src="https://img.shields.io/badge/HotpotQA-E65100?style=flat-square">
<img src="https://img.shields.io/badge/Multi--Hop_QA-189FDD?style=flat-square">
<img src="https://img.shields.io/badge/Question_Answering-00897B?style=flat-square">
</p>

**Team:** Rana Shoaaib Mehmood, Rizwan Ahasan Pathan, Danin Namiranian, Quang Ngo, Gideon Nazarian, Behzad Rezvani  
**Affiliation:** University of Southern California (USC) · CSCI 544 Applied Natural Language Processing  
**Project Type:** Applied NLP · Generative AI · Information Retrieval  
**Focus Areas:** Adaptive RAG, Parameter-Efficient Fine-Tuning, Hybrid Search, Query Decomposition, Retrieval Evaluation  
**Project Report:** [Final Report](final-report.pdf)

---

## Overview

Can a lightweight language model learn when a second search is worth its cost? This research evaluates adaptive retrieval planning for question answering, using measured evidence retrieval outcomes rather than question-type labels to supervise a structured query planner. The final study compares six systems on 500 held-out HotpotQA and SQuAD questions while keeping retrieval, reranking and answer generation fixed.

**Key finding:** The fine-tuned planner reduces reranking work by approximately 60% versus always-SPLIT and 22% versus prompted planning, but does not improve retrieval quality over the cheaper always-ONCE baseline.

<p align="center">
  <img src="images/research-summary.png" alt="Research summary and reported cost reductions" width="100%">
</p>

---

## System Architecture Pipeline

<p align="center">
  <img src="images/adaptive-rag-pipeline.png" alt="Final report inference pipeline" width="100%">
</p>

The final report describes BGE-small-en-v1.5 embeddings, hybrid vector weight 0.7, 20 candidates per search, BGE-reranker-base, a relevance threshold of 0.8, and seven final context passages. SPLIT reserves two passages per subquery before filling the remaining context.

## Planner Training (Final Report)

<p align="center">
  <img src="images/slm-fine-tuning-pipeline.png" alt="Outcome-supervised QLoRA planner training" width="100%">
</p>

- Teacher-generated ONCE and SPLIT plans for 1,000 questions; execute both and select SPLIT only for a mean Recall@1–7 gain of at least 0.1.
- 951 ONCE and 49 SPLIT labels; 800 training and 200 validation examples.
- Qwen2.5-1.5B-Instruct, 4-bit LoRA, rank 16, alpha 32, dropout 0.05, learning rate 2e-4, three epochs.
- Weighted objective: 0.25 decision loss + 0.75 plan-generation loss.
- Threshold 0.1067; tied scores resulted in a 15.8% test SPLIT rate.

---

## Selected Results

Final report, Table 2 (500 held-out questions; metrics conditional on successful completion).

| System | Completed | Recall@7 | nDCG@7 | EM | F1 | Reranked pairs |
|---|---:|---:|---:|---:|---:|---:|
| Always-ONCE | 496 | 0.805 | 0.782 | 0.377 | 0.482 | 26.3 |
| Always-SPLIT | 497 | 0.807 | 0.778 | 0.382 | 0.485 | 95.6 |
| Prompted | 494 | 0.788 | 0.773 | 0.346 | 0.458 | 49.0 |
| Fine-tuned forced ONCE | 499 | 0.804 | 0.779 | 0.379 | 0.474 | 26.3 |
| Fine-tuned forced SPLIT | 499 | 0.812 | 0.785 | 0.377 | 0.482 | 91.1 |
| Fine-tuned adaptive | 500 | 0.798 | 0.773 | 0.380 | 0.472 | 38.3 |

<p align="center">
  <img src="images/experimental-results.png" alt="Reported retrieval and answer metrics" width="100%">
</p>

### Computational Efficiency

<p align="center">
  <img src="images/retrieval-cost-quality.png" alt="Recall versus reranking work" width="100%">
</p>


Paired bootstrap analysis (10,000 resamples) and Holm correction found no significant primary quality contrasts. Reranked pairs are a compute proxy, not measured latency or monetary cost. The findings motivate routing informed by retrieval-time evidence rather than question-only decisions.

---

## Repository Structure

```text
src/          Data preparation, embeddings, Weaviate ingestion, prompted planning,
              retrieval, reranking, generation and evaluation
scripts/      Archived training and Slurm scripts (incomplete historical version)
datasets/     Pilot Parquet subsets
results/      Three pilot validation runs (50 questions each)
images/       Final-report-derived diagrams and experimental charts
final-report.pdf
requirements.txt
.env.example
README.md
```

## How to Run (Locally)

The supplied source snapshot supports the three prompted/fixed pilot baselines. Use Python 3.11, a compatible PyTorch environment and an authorized Weaviate instance. Dependency pins are retained from the archive, converted to UTF-8, with pyarrow added for Parquet support; installation has not been tested.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set the Weaviate API key and HTTP/gRPC hosts in `.env` or your environment. The configuration expects TLS on port 443. Configure your own endpoint before running. Ingestion may modify the configured collection; use a dedicated instance.

```bash
python -c 'from dotenv import load_dotenv; load_dotenv(); from src.main import ingest_data; ingest_data()'
python -c 'from dotenv import load_dotenv; load_dotenv(); from src.main import main; main("pilot_reproduction", planner_strategy="prompted")'
```

Available planner strategies: `prompted`, `always_once`, `always_split`.

## Reproducibility and Limitations

The archive contains an earlier implementation snapshot, not the complete final experimental code. Its training script targets Qwen2.5-3B, references a missing planner module and missing label files, and differs from the final report's 1.5B configuration. Final adapters, final per-question test outputs and statistical-analysis scripts are not included. The final results above are transcribed from the report, not independently reproduced. Archived training scripts are retained for reference, not advertised as runnable. Python syntax was checked; dependency installation, database ingestion and model execution were not tested.

## Data Sources and References

- [HotpotQA](https://hotpotqa.github.io/) — multi-hop question answering.
- [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) — reading comprehension.
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
- [BGE embeddings](https://huggingface.co/BAAI/bge-small-en-v1.5) and [BGE reranker](https://huggingface.co/BAAI/bge-reranker-base).
- [Weaviate](https://weaviate.io/developers/weaviate).
- Full research references and statistical details: [Final Report](final-report.pdf).

Dataset and model reuse is subject to the respective upstream terms. Confirm team permission before public redistribution.

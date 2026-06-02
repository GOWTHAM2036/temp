# Performance Benchmarks

The following targets are intended for a laptop-class development machine with Chroma enabled and Gemini network latency excluded from local retrieval measurements.

| Scenario | Target |
|---|---:|
| TXT ingestion, 1 MB | < 2 seconds |
| PDF ingestion, 100 pages text-native | < 20 seconds |
| Chunking throughput | > 2 MB/sec |
| Dense retrieval over 10,000 chunks | < 250 ms |
| Hybrid retrieval and rerank, top 20 | < 800 ms |
| Chat orchestration excluding LLM | < 1 second |
| API p95 health latency | < 50 ms |

## Measurement Method

1. Load a representative corpus.
2. Run 50 warm retrieval queries.
3. Record trace logs and dashboard JSON from `reports/dashboards/usage-dashboard.json`.
4. Run an evaluation set with expected chunk IDs.
5. Report precision, recall, MRR, faithfulness, hallucination rate, p50 latency, and p95 latency.

## Competition Demo Benchmark

Use a mixed corpus:

- 3 PDFs with page metadata.
- 2 DOCX reports.
- 5 TXT or Markdown notes.
- 1 CSV dataset.
- 1 public web page.

Ask 20 labeled questions, including 5 questions with no supporting evidence. Strong systems should answer unsupported questions with the fallback response.

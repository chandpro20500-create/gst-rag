# GST RAG

Ask a question about GST and get an answer with source file and page number. Plain Python, no LangChain.

## Results (30 questions)
| | chunk 1000 | chunk 500 |
|---|---|---|
| chunks | 1704 | 3328 |
| hit@1 | 60% | 60% |
| hit@3 | 77% | 77% |
| hit@5 | 83% | 80% |

Chunk size 500 made no real difference, so I kept 1000.

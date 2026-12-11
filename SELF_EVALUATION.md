# Python migration self-evaluation

| Area | Verified result |
| --- | --- |
| Completeness | Python API, setup guide, policies, evaluation script, reviewed CSV and write-up are included. |
| Accuracy | The Python service produced 12 correct answers, 3 correct refusals and zero failures on the supplied questions. All 14 citation quotes matched the relevant policy sections. |
| Regression coverage | Nineteen Python tests and eight additional live questions passed, including changed financial amounts and a mixed supported and unsupported question. |
| Retrieval | Dense cosine and BM25 keyword rankings are combined with reciprocal-rank fusion before MiniLM reranking. BM25/RRF uses the Python standard library, so setup commands and package requirements are unchanged. |
| Reproducibility | The package versions are pinned, MiniLM downloads are checksum-verified, and each review is tied to the question and actual HTTP response. |
| Known limits | The longest request in the latest recorded run took 43.08 seconds. Load performance and accuracy on an independently written question set still need evaluation. |

The original five failures and the changes that addressed them are described in [the write-up](WRITEUP.md).

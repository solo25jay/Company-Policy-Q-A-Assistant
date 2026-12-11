# Company Policy Q&A Assistant

A Python REST service that answers employee questions from ten fictional Kestrel Nova policies. Answers include the policy file, numbered section and exact source text. The service refuses a question when it cannot find support for every part.

## Install and run

The project was tested with 64-bit Python 3.14 on Windows and a local Ollama installation. Install Python and Ollama, start Ollama, and open PowerShell in the folder containing `server.py`. First-time setup needs internet access to download Python packages and model weights.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.reranker
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe server.py
```

The model-preparation command checks both MiniLM files against pinned SHA-256 hashes. Startup embeds the policy sections and warms the models. Wait for `Application startup complete` and the Uvicorn listening address. Keep this terminal open. On subsequent starts, run Ollama and repeat the last command. On macOS or Linux, use `python3.14 -m venv .venv` and substitute `.venv/bin/python` for the Windows interpreter path.

In a second PowerShell window, check the service and ask a question.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{ question = 'How much paternity leave do I get?' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType application/json -Body $body | ConvertTo-Json -Depth 5
```

Expect `status: ok` from the health check. The answer to the example is 10 working days at full pay, citing section 2 of the parental leave policy.

## API and configuration

Starlette handles JSON requests and Uvicorn listens on `127.0.0.1:8000` by default. Set environment variables in the shell before starting the service. [.env.example](.env.example) lists the defaults. For example, `$env:PORT = '8080'` changes the port in PowerShell.

| Variable | Purpose |
| --- | --- |
| `PORT` | API port, default 8000 |
| `POLICY_DIR` | Directory of numbered Markdown policies |
| `OLLAMA_URL` | Ollama host, default `http://127.0.0.1:11434` |
| `CHAT_MODEL` | Passage selection and verification, default `qwen2.5:3b` |
| `EMBED_MODEL` | Retrieval embeddings, default `nomic-embed-text` |
| `API_URL` | Evaluation client address, default `http://127.0.0.1:8000` |

`POST /ask` accepts a JSON object with a `question` of 1–1000 characters. It echoes the original question and returns `answered`, `answer` and `citations`. Refusals have an empty citations array. Malformed JSON returns 400, invalid questions return 422, and provider failures or the 55-second application deadline return 500. An HTTP error counts as a test failure.

## How the assistant works

1. **Split by section.** The ten files produce 48 passages. Keeping each numbered section together preserves exceptions, eligibility conditions and citation locations.
2. **Retrieve by meaning and terms.** Nomic generates local embeddings for policy sections and each focused part of a question. Dense cosine ranking is combined with BM25 keyword ranking over each section's title and text using reciprocal-rank fusion (`k=60`). BM25 uses the Python standard library, so this adds no package, model download or setup command. The small corpus is rebuilt in memory at startup.
3. **Rerank candidates.** The eight highest fused retrieval passages go to the quantized MiniLM MS MARCO cross-encoder, revision `a091443`. Python Tokenizers and ONNX Runtime compare each question with each passage. Qwen selects among the four highest cross-encoder results, so a relevant section ranked fifth by retrieval can still be considered without expanding the generation prompt.
4. **Decide whether the evidence is sufficient.** Qwen selects a passage number or zero for each part. A negative MiniLM score triggers a second support check. If any part lacks support, the entire request receives a refusal. All parts share one request deadline.
5. **Build the response from the policy.** Python copies cited text directly from the selected sections. It applies supported monetary caps, approval thresholds and repayment percentages with decimal arithmetic. Test questions and grading files are used only by the evaluator.

## Run the tests and evaluation

From the project folder, run the following in a second PowerShell window with the service running. The unit and HTTP-handler tests can also run independently of the live models.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe evaluate.py run
.\.venv\Scripts\python.exe evaluate.py additional
```

The evaluator sends all 15 test questions to the live API. It saves timings and full responses in `results/raw.json`, ungraded rows in `results/unreviewed.csv`, and a review template in `results/review-draft.json`. Compare each reply with the source policies. Record the outcome and any failure explanation in `results/review.json`, keeping the response fingerprint so each review matches the reply it describes.

```powershell
.\.venv\Scripts\python.exe evaluate.py review
.\.venv\Scripts\python.exe evaluate.py verify
```

The review step writes the final [results.csv](results.csv) and counts. Verification checks the question list, current response fingerprints, source quotes, calculations, reviewed rows and summary. To collect a separate audit run without replacing the submitted evidence, pass `--results-dir .cache/audit` to the evaluator and `--csv .cache/audit/results.csv` when grading or verifying it. The optional `python -m src.inspect_retrieval` diagnostic saves the initial retrieval ranking for each test question.

## Latest evaluation

| Run | Correct answers | Correct refusals | Failures |
| --- | ---: | ---: | ---: |
| Original baseline | 7 | 3 | 5 |
| Python service | 12 | 3 | 0 |

The latest Python run returned HTTP 200 for all 15 requests. Its slowest response took **43.08 seconds**, and its median was **18.14 seconds**. All 14 returned citation quotes matched their policy sections. All **19 Python tests** and **8 additional live regression checks** passed. Adding BM25/RRF and reranking eight candidates left the original 15 reviewed answers and citations unchanged; all eight additional checks passed. The additional cases include changed amounts and unsupported benefits. These results apply to the tested examples. [Failure analysis and limitations](WRITEUP.md)

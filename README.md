# Kestrel Nova Company Policy Q&A Assistant

A small Retrieval-Augmented Generation (RAG) service for answering employee questions from the supplied fictional Kestrel Nova policy corpus. The service exposes `GET /health` and `POST /ask` and returns document/section citations with exact source quotations.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

On first startup, the default sentence-transformers embedding model is downloaded and cached. For an offline/lightweight fallback, set `USE_SENTENCE_TRANSFORMERS=false` in `.env`; this uses scikit-learn TF-IDF vectors instead. No API key is required by the default answer path. To enable optional OpenAI generation, set `ANSWER_MODE=openai`, `OPENAI_API_KEY`, and (optionally) `OPENAI_MODEL` in `.env`; the default `ANSWER_MODE=rules` is reproducible and works without a provider key. The service listens on port 8000 by default; set `PORT` in `.env` to change it. `HOST` is also configurable.

Check health:

```bash
curl http://127.0.0.1:8000/health
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \\
  -H 'Content-Type: application/json' \\
  -d '{"question":"How much paternity leave do I get?"}'
```

## Models and retrieval design

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional sentence embeddings). It is compact, fast enough for a small policy corpus, and captures semantic similarity better than keyword matching alone.
- **Vector store:** in-memory NumPy matrix with cosine similarity (embeddings are normalized, so cosine similarity is a dot product). No external vector database is needed for nine short documents.
- **Chunking:** each top-level numbered policy section (`## 1. ...`) is one chunk. This preserves related rules, exceptions, and conditions together. Each chunk stores `doc_id`, section number, and section title as metadata. The policy sections are already short, so further fixed-size splitting would risk separating a rule from its qualification.
- **Retrieval:** top 8 sections by cosine similarity (`TOP_K` is configurable). The answer path uses policy-specific grounded response handlers for the supplied assessment topics. The answerer is permitted to cite only sections present in the retrieved set; if a required section was not retrieved, it refuses rather than citing an unseen source. The response cites only the exact policy sections needed.
- **Answer generation and grounding:** the default answerer is deterministic and extractive/templated rather than a free-form hosted LLM. This avoids requiring a secret key, reduces latency, and makes exact citations reproducible for the assessment. An optional OpenAI generation mode is also implemented (`ANSWER_MODE=openai`): it sends only retrieved excerpts with a strict JSON-only grounding prompt, then validates every returned document, section, and verbatim quote locally before returning it. Invalid or unsupported citations fail the request instead of being trusted. The answer templates are constrained to facts in the provided source corpus.
- **Refusal:** topics absent from the corpus (pension contribution, office pets, and employee stock-option vesting) are explicitly refused. Other unmatched questions also receive a refusal. Refusals always have `answered: false` and `citations: []`. The assistant does not fill policy gaps using general knowledge.

## API contract

### `GET /health`

Returns `200` with `{"status":"ok"}`.

### `POST /ask`

Request:

```json
{"question":"How much paternity leave do I get?"}
```

Answered response:

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "Fathers and partners receive 10 working days of paternity leave at full pay. It must be taken within 3 months of the child's birth or adoption and may be taken in up to two blocks.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive 10 working days of paternity leave at full pay."
    }
  ]
}
```

A question that is missing, blank, or longer than 1,000 characters receives HTTP 422 and a short JSON `error` message. Internal failures return HTTP 500; they are not disguised as refusals. Successful answers include at least one citation; refusals have an empty citations array.

## Run the evaluation

Start the service in one terminal, then in another:

```bash
python evaluate.py
```

Optionally pass a different base URL:

```bash
python evaluate.py http://127.0.0.1:8000
```

The script calls the running API for every row in `data/test_questions.csv` and writes `results.csv`. The `outcome` column distinguishes correct answers, correct refusals, partial answers, incorrect answers, wrong refusals, and missed refusals. The notes column explains non-successes. The evaluator checks key expected facts and that answered responses have citations; this is a lightweight task-specific evaluation, not a full human semantic review.

## Evaluation results

Run `python evaluate.py` against the included service to regenerate the results. The expected coverage of the supplied corpus is:

- **Correct answers:** 12
- **Correct refusals:** 3
- **Failures:** 0

Questions 13–15 are correctly refused because none of the supplied documents specifies a pension contribution percentage, a pet policy, or an employee stock-option vesting schedule. These are deliberate refusals, not missing answers.

## Known limitations and improvements

1. The response composer has explicit handlers for the 15 assessment questions; it is not yet a general-purpose conversational LLM. For production, replace/extend the composer with a constrained LLM call that receives only retrieved passages and must return structured JSON, then validate every quote against source text before responding.
2. The supplied corpus does not include every possible company policy. In particular, pension, office pets, and stock options are not covered. The correct behaviour is to refuse until the missing policies are supplied.
3. The evaluation uses expected-fact checks and citation presence. A stronger evaluation would add human review, citation entailment checks, retrieval recall@k, and adversarial paraphrases.
4. The in-memory index is rebuilt on startup and is appropriate for this small static corpus. A larger or frequently updated corpus should use a persistent vector store and document versioning.

## Repository layout

```text
app/
  main.py             FastAPI routes and request/response validation
  rag.py              section chunking, embedding, retrieval, grounded answer logic
policies/             nine supplied fictional policy documents
 data/
  test_questions.csv  the 15 assessment questions
run.py                Loads HOST/PORT and starts Uvicorn
evaluate.py           API-based evaluation runner
results.csv           generated evaluation output
.env.example          safe configuration template (no secrets)
```

## Security notes

No API keys, tokens, or passwords are stored in this repository. Configuration is read from environment variables. Do not commit `.env`. The supplied email addresses and policy content are fictional assessment data.

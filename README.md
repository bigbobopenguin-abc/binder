# Binder

A chatbot that answers questions about the Original Prusa MK4 from six documents:
the manufacturer handbook (PDF), two Prusa Knowledge Base articles saved as PDF
(regular maintenance, layer shifting), a site SOP (PDF), a quick guide (DOCX) and a
maintenance sheet (XLSX). Each answer shows the file and page next to every fact.
Clicking a source opens that page with the lines Binder used highlighted.

EG2A57 AI Engineering Project, team 67ATE9.

## Run from the project root

Use Python 3.12 in an isolated environment. The index, preview pages and figure labels
are included. Run these commands from the folder containing app.py.

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# On macOS or Linux use source .venv/bin/activate instead.
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. With no keys Binder returns searchable excerpts.
Set environment variables before launching. Copying .env.example alone does not load them.

Use **Search in** to restrict retrieval to a document. Word and Excel citations
show a numbered reading copy plus the original section or cell range.
Citations are checked before display. If a response has an unknown evidence ID,
is missing required citations or claims a conflict with fewer than two cited files,
Binder shows excerpts. Valid references do not guarantee factual accuracy.

## Reproduce the checks

- `python scripts/eval_retrieval.py --bm25-only` saves offline results in
  data/bm25_eval.json without overriding the chosen cloud mode.
- `python scripts/eval_evidence.py` checks exact rows, sections and figure choices.
  The document or page is supplied in these development cases.
- `python scripts/eval_retrieval.py` calls Azure, incurs usage and refreshes both
  embeddings and the three-mode evaluation. An embedding outage aborts the comparison.
- `python scripts/eval_evidence.py --answers` makes 43 model requests and creates
  answer_review.jsonl for manual scoring. Use only with an approved configured service.
  Archive previous results first. The script refuses to overwrite them.
- Read the implementation guide and code appendix under docs/. Treat the original
  retrieval question tables as baseline records. The latest offline run is separate.

## How it works

1. `scripts/build_index.py` reads the documents in `source_docs/` and writes
   `data/index.json` (passages with file, page and line positions),
   `public/figures/` (pictures cut from the PDFs) and `public/pages/` (page images).
2. When someone asks a question, `app.py` finds the best passages
   (`binder/retrieval.py`) with one of three search modes: BM25 keyword search,
   meaning-based search (embeddings from the Foundry resource), or hybrid (both,
   combined with reciprocal rank fusion).
3. `scripts/eval_retrieval.py` runs the test questions in
   `tests/retrieval_questions.json` through all three modes, reports Hit@5 and MRR,
   and saves the winner to `data/retrieval_eval.json`. The app then uses that mode.
4. `binder/llm.py` sends the question and passages to GPT‑5.4 mini on Microsoft
   Foundry, which must cite them as `[E1]`, `[E2]`… The server drops any citation
   that was not retrieved. (Claude is still supported: `LLM_PROVIDER=anthropic`.)
5. The page (`public/index.html`) turns citations into clickable chips, shows
   figures from the cited pages, and flags conflicts, clarifying questions and
   unanswerable questions. The sidebar lists the questions asked in this session.

Without an API key the app still runs and shows the matching passages.

## Settings

| Variable | Default | Purpose |
|---|---|---|
| `AZURE_OPENAI_API_KEY` | — | Key of your Foundry / Azure OpenAI resource (server only) |
| `AZURE_OPENAI_ENDPOINT` | — | e.g. `https://your-resource.openai.azure.com` |
| `AZURE_OPENAI_DEPLOYMENT` | `gpt-5.4-mini` | Deployment name of the chat model |
| `AZURE_OPENAI_EMBED_DEPLOYMENT` | `text-embedding-3-large` | Deployment name of the embedding model |
| `BINDER_RETRIEVAL` | from evaluation | Force `bm25`, `semantic` or `hybrid` |
| `BINDER_EFFORT` | `low` | Reasoning effort; `low` keeps replies fast |
| `BINDER_ACCESS_CODE` | empty | Shared password asked for on the welcome page |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | — | Supabase project that saves users and history (see above) |
| `KV_REST_API_URL`, `KV_REST_API_TOKEN` | — | Optional alternative: Upstash Redis |
| `LLM_PROVIDER` | `azure_openai` if its key is set | `anthropic` to use Claude (`ANTHROPIC_API_KEY`, `BINDER_MODEL`) |

## Users and saved history

Opening Binder shows a welcome page (it asks for `BINDER_ACCESS_CODE` if one is
set), then **Who's using Binder?**, where people pick or add a user with a role
(Technician, Operator, Student, Supervisor). Binder adjusts how much detail it
gives to the role. Each user's conversations are listed in the sidebar.

History is saved in **Supabase** (free plan):

1. Create a project at supabase.com, or in Vercel open **Storage → Supabase** and connect it to this project.
2. In Supabase, open **SQL Editor → New query**, paste `supabase/schema.sql` and press **Run**.
   It creates `binder_profiles` and `binder_chats` with row level security on.
3. In Vercel, **Settings → Environment Variables**, add `SUPABASE_URL` (Project Settings → API → Project URL)
   and `SUPABASE_SERVICE_ROLE_KEY` (the `service_role` secret key, server only). The Vercel integration adds
   these for you. Redeploy.

The key stays on the server; the browser never talks to Supabase directly.
Without Supabase (or Upstash Redis via `KV_REST_API_URL`/`KV_REST_API_TOKEN`), users and history
are saved in each person's browser only.

Users are a convenience, not accounts: anyone with the access code can pick any
user. Don't store anything private in questions.

## Changing the documents

Work in a separate copy. Keep the original files and index together for rollback.
For changed PDFs review the source hashes, figure IDs and descriptive labels in
`data/figure_labels.json` before rebuilding. A null label hides decorative images.
Update `source_docs/source_manifest.json` with the approved PDF source information.
Put the files in `source_docs/`, update `AUTHORITY` in `scripts/build_index.py`
and `DOCS` at the top of the script in `public/index.html`, then rebuild the index with `python scripts/build_index.py`.
Update document descriptions in binder/llm.py as needed. Refresh embeddings after
passage changes, repeat the checks, then restart the app. Deployment assets in public/
can be served directly even when a chat access code is configured. Keep the project
private unless you have permission to distribute the material.

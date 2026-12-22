# Binder

A chatbot that answers questions about the Original Prusa MK4 from six documents:
the manufacturer handbook (PDF), two Prusa Knowledge Base articles saved as PDF
(regular maintenance, layer shifting), a site SOP (PDF), a quick guide (DOCX) and a
maintenance sheet (XLSX). Each answer shows the file and page next to every fact.
Clicking a source opens that page with the lines Binder used highlighted.

EG2A57 AI Engineering Project, team 67ATE9.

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

## Run on your computer

```bash
pip install -r requirements-dev.txt
```

```bash
python scripts/build_index.py
```

Put your Foundry settings in `.env.local` (see `.env.example`), load them, then:

```bash
python scripts/eval_retrieval.py
```

```bash
uvicorn app:app --reload
```

Then open http://localhost:8000. Run the tests with `pytest -q`.

## Deploy to Vercel

1. Push this folder to a GitHub repository.
2. On vercel.com, choose **Add New → Project**, import the repository and deploy
   (Vercel detects FastAPI from `app.py` and `requirements.txt`).
3. Under **Settings → Environment Variables**, add `AZURE_OPENAI_API_KEY` and
   `AZURE_OPENAI_ENDPOINT` (and the deployment names if yours differ).
   Optionally add `BINDER_ACCESS_CODE` so only people with the code can ask questions
   (each question costs API credit). Redeploy after adding variables.

Or with the Vercel CLI: `vercel` for a preview, `vercel --prod` for production.

`source_docs/` is not deployed (see `.vercelignore`). The page images and
figures are. The documents are copyrighted by their owners, so keep the
deployment private (Vercel **Deployment Protection**, or the access code) unless
you have permission to publish them.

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

Put the files in `source_docs/`, update `AUTHORITY` in `scripts/build_index.py`
and `DOCS` at the top of the script in `public/index.html`, then rebuild the index.

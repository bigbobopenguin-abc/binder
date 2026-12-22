# Binder

A chatbot that answers questions about the Original Prusa MK4 from four documents:
the manufacturer handbook (PDF), a site SOP (PDF), a quick guide (DOCX) and a
maintenance sheet (XLSX). Each answer shows the file and page next to every fact.
Clicking a source opens that page with the lines Binder used highlighted.

EG2A57 AI Engineering Project, team 67ATE9.

## How it works

1. `scripts/build_index.py` reads the documents in `source_docs/` and writes
   `data/index.json` (passages with file, page and line positions),
   `public/figures/` (pictures cut from the PDFs) and `public/pages/` (page images).
2. When someone asks a question, `app.py` finds the best passages with BM25
   keyword search (`binder/retrieval.py`).
3. `binder/llm.py` sends the question and passages to Claude, which must cite
   them as `[E1]`, `[E2]`… The server drops any citation that was not retrieved.
4. The page (`public/index.html`) turns citations into clickable chips, shows
   figures from the cited pages, and flags conflicts, clarifying questions and
   unanswerable questions.

Without an API key the app still runs and shows the matching passages.

## Run on your computer

```bash
pip install -r requirements-dev.txt
```

```bash
python scripts/build_index.py
```

```bash
ANTHROPIC_API_KEY=your-key uvicorn app:app --reload
```

Then open http://localhost:8000. Run the tests with `pytest -q`.

## Deploy to Vercel

1. Push this folder to a GitHub repository.
2. On vercel.com, choose **Add New → Project**, import the repository and deploy
   (Vercel detects FastAPI from `app.py` and `requirements.txt`).
3. Under **Settings → Environment Variables**, add `ANTHROPIC_API_KEY`.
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
| `ANTHROPIC_API_KEY` | — | Claude API key (server only, never in the browser) |
| `BINDER_ACCESS_CODE` | empty | Shared password for asking questions |
| `BINDER_MODEL` | `claude-sonnet-5-5` | Model ID, e.g. `claude-sonnet-5` |
| `BINDER_EFFORT` | `low` | How much the model thinks; `low` keeps replies fast |
| `LLM_PROVIDER` | `anthropic` | To switch provider later, add a function in `binder/llm.py` |

## Changing the documents

Put the files in `source_docs/`, update `AUTHORITY` in `scripts/build_index.py`
and `DOCS` at the top of the script in `public/index.html`, then rebuild the index.

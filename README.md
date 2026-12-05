# Ritish Khandelwal — Portfolio

A fast, modern, single-page portfolio website. Pure HTML/CSS/JS — no build step, no dependencies, deployable anywhere.

## Run locally

```powershell
python -m http.server 8321
# then open http://localhost:8321
```

Or just open `index.html` directly in a browser.

## IMPORTANT: Before you publish — replace placeholder content

The four **projects are real and built** — see `projects/` below; you can demo every claim on the site. However, the **experience bullets and impact metrics are still realistic placeholders** — replace them with what you actually did at Meditab, with numbers you can defend in interviews:

1. **Impact metrics** (`#impact` section in `index.html`) — the six stat cards. Replace with real numbers: actual % improvements, real counts of features shipped, real uptime, real users affected.
2. **Experience bullets** (`#experience`) — rewrite each bullet as: *what you built → how → measurable outcome*. Only claim what you actually did.
3. **Projects** (`#projects`) — DONE: cards describe the real projects in `projects/`. Once you push this folder to GitHub, update the four project links from `projects/<name>/README.md` to the GitHub URLs.
4. **LinkedIn URL** — currently `https://www.linkedin.com/in/ritish-khandelwal` (a guess). Search `index.html` for `linkedin.com` and replace both occurrences with your real profile URL.
5. **Resume** — export your resume as `resume.pdf` in this folder (the nav/hero button already links to it), or update the link.

## The projects (the proof behind the portfolio)

Seven production-style AI engineering projects in `projects/` — pure Python stdlib, no installs, **110 tests passing**, all runnable offline with deterministic mock LLMs (set `OPENAI_API_KEY` to use real models):

```powershell
python -m pytest projects/ -v                 # 110 tests
python projects/clinical_docs_agent/demo.py   # multi-agent clinical documentation
python projects/medical_rag/demo.py           # hybrid RAG with citations
python projects/medical_rag/evals/runner.py   # RAG eval gate
python projects/llmops_toolkit/demo.py        # PII/evals/guardrails/observability
python projects/claims_automation/demo.py     # claims auto-adjudication batch
```

| Project | What it proves you know |
|---------|------------------------|
| `clinical_docs_agent` | Multi-agent orchestration, custom state-graph runtime, tool use, critic loops, human-in-the-loop, safety guardrails |
| `medical_rag` | Hybrid retrieval (dense + BM25 + RRF), reranking, query rewriting, caching, eval-driven iteration |
| `llmops_toolkit` | Prompt versioning, regression evals, PII redaction, hallucination detection, cost/latency observability |
| `claims_automation` | Extraction confidence, rules engines, explainable routing, batch processing metrics |

**Interview prep**: each project's README has a "Why it's built this way" section — those are your talking points. Be ready to demo live and walk through the code.

Other spots are marked with `TODO` / `NOTE` comments in `index.html`.

## Deployment — LIVE

**Live at: https://ritish65.github.io/portfolio/** (GitHub Pages, auto-deploys on every push to `main`)

Repo: https://github.com/ritish65/portfolio

To update: edit files → `git add -A && git commit -m "..." && git push` — the site redeploys in ~1 minute.

> Note: your older TypeScript portfolio still lives in the separate `ritish65.github.io` repo and serves the root domain. If you want THIS portfolio at the root domain instead, either replace that repo's content or move this one there — but back up the old one first.

## Customizing

- **Colors**: edit the CSS variables in `:root` at the top of `styles.css` (`--accent`, `--accent-2`, `--gradient`).
- **Sections**: each section in `index.html` is clearly commented; delete or reorder freely.
- **Fonts**: Inter + JetBrains Mono from Google Fonts (swap in `<head>` of `index.html`).

## Structure

```
index.html    — all content/markup
styles.css    — theme + layout + responsive design
script.js     — scroll animations, count-up metrics, mobile nav
```

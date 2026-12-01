# museumbot

Museum audio guides written by an LLM and personalized on Falk's five visitor categories
(Explorer, Facilitator, Experience Seeker, Professional/Hobbyist, Recharger).

Three questions:

1. **Do the texts really change with the category?** We look at the texts in embedding space
   (Qwen3-Embedding and BGE-M3), after removing what depends on the artwork: probes, steering
   directions, split-half stability, prompt ablation.
2. **Does an LLM judge playing the visitor prefer the text for its own category?** GLM-5.3 compares
   pairs of texts, in both orders.
3. **And real visitors?** A study at the Herzog Anton Ulrich Museum (Braunschweig), with an offline web
   app for iPads and phones, and an LLM "twin" of each visitor that repeats the same trials.

There are also texts for visitors with two motivations, generated as a product of experts (the
next-token distributions of two prompts combined at each step).

Code and comments are in Italian.

## Layout

```
src/museumbot/
  common/          paths, prompts, text cleaning, corpus definitions
  corpus/          artworks from Wikidata and Wikipedia -> data/
  generation/      text generation (OpenRouter, vLLM on Kaggle, MLX), mixing, TTS
  rq1_embeddings/  embeddings and analyses in embedding space
  rq2_judge/       LLM judge with a persona
  rq3_visitors/    visitor data: collection, transcription, summary, LLM twin
  explore.py       DuckDB database to query texts, scores and judgments
kaggle/            Kaggle notebooks (Gemma 4 31B with vLLM on T4 GPUs)
rq3_app/           web app for the museum study (static page, works offline)
rq3_pages/         server for the app (Cloudflare Pages Functions + D1)
data/              artworks, generated texts, embeddings, judgments
results/           metrics as JSON
figures/           plots
tests/             unit tests
```

The museum study is in `data/rq3/visitors.jsonl`: one line per visitor session that was
used, with the ratings for each artwork and the comments (written, or spoken and transcribed,
with an Italian translation). There are no audio recordings, no device names and no times.
The texts of the museum's own audio guide are not in the repository either, so
`rq3_visitors.twin` cannot be run from a clone.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env          # API keys (OpenRouter, Ollama Cloud)
.venv/bin/python -m pytest -q
node --test rq3_app/tests/*.test.js rq3_pages/tests/*.test.js
```

Scripts run as modules from the repository root, for example:

```bash
PYTHONPATH=src .venv/bin/python -m museumbot.rq1_embeddings.embed --model qwen --corpus main --all-variants
PYTHONPATH=src .venv/bin/python -m museumbot.rq1_embeddings.analyze --model qwen
PYTHONPATH=src .venv/bin/python -m museumbot.rq2_judge.analyze
```

Most scripts take options: see `--help`.

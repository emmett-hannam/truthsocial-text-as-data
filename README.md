# Truth Social 2024 Election — A Text-as-Data Analysis

A computational text-analysis of political discourse on **Truth Social** around the 2024 U.S.
presidential election. Final project for UVA's **DS 5001 (Exploratory Text Analytics / Text as Data)**,
taking ~1.58M raw posts through a full NLP pipeline: ingestion → parsing → annotation → vectorization →
dimensionality reduction → topic modeling → word embeddings → sentiment → synthesis.

> 🗓️ Spring 2026 · 🐍 Python (NLTK, scikit-learn, gensim, pandas) · 📓 Jupyter + a single reproducible `regenerate.py`
>
> 📦 *Archival/portfolio import (2026): re-homed into my consolidated GitHub. The original git history is
> preserved. The raw 1.58M-post source CSV (~1.4 GB) is **not** included — it exceeds GitHub's file limits;
> the pipeline ships the derived tables instead, and `regenerate.py` rebuilds the models from those.*

## The analysis

Starting from ~1.58M scraped posts, the pipeline stratified-samples ~27K posts (~1M tokens) and applies:

- **Ingestion & parsing** — HTML/URL stripping, NLTK sentence/word tokenization → an OHCO-structured corpus
- **Annotation** — POS tagging (Penn Treebank → universal tags), Porter stemming
- **Vectorization** — bag-of-words → TF-IDF (sublinear TF, smoothed IDF) → L2-normalized reduced space
- **Dimensionality reduction** — PCA (via SVD) over the TF-IDF matrix
- **Topic modeling** — Latent Dirichlet Allocation (K=10)
- **Word embeddings** — gensim Word2Vec (skip-gram), visualized with t-SNE
- **Sentiment** — AFINN lexicon scoring over time
- **Synthesis** — integrated "riffs" combining PCA + LDA + sentiment

### Headline findings

- The discourse decomposes along a few interpretable axes — *devotional vs. retributive*,
  *calendar/event vs. geographic*, and an *anti-establishment/conspiracy* dimension.
- A surprisingly large, cohesive **religious** sub-community (scripture/prayer vocabulary) is consistently
  positive in tone (~11% of topic mass).
- Conspiratorial vocabulary fragments into distinct LDA topics (Hunter Biden/Russia, QAnon,
  anti-establishment retribution).
- Overall sentiment is mildly positive (mean AFINN ≈ +0.37) with a heavy negative tail on
  conspiracy/anti-Biden keywords; family/holiday terms are the most positive.

## Repository layout

```
notebooks/    00_FinalProject (the full report) + 01–07 stage notebooks (ingest → riffs)
scripts/      standalone Python for each pipeline stage + helpers
data/         small derived tables (PCA/LDA tables, sentiment vocab) + JSON stage-summaries
              (the large tables — TFIDF, LIB, CORPUS, BOW, DTM, VOCAB, W2V — are git-ignored for size; regenerate them)
images/       9 publication-quality figures (PCA, LDA-in-PCA, t-SNE, sentiment-over-time, riffs)
regenerate.py one script to rebuild every stage end-to-end from the derived tables
```

## Reproducing

```bash
pip install pandas numpy nltk scikit-learn gensim afinn matplotlib
python regenerate.py                      # rebuild all stages
python regenerate.py --stage lda --stage w2v   # or specific stages
```

NLTK data downloads on first run. To keep the repo lightweight, the **large** derived tables
(`TFIDF`, `LIB`, `CORPUS.csv.gz`, `BOW`, `DTM`, `VOCAB`, `VOCAB_W2V`) are **not committed** — only the
small PCA/LDA tables, sentiment vocab, and JSON stage-summaries are. Re-run the early pipeline stages
(`01_ingest` → `02_derived`) to rebuild the large tables; the original ~1.4 GB raw dataset is also not
committed. The full narrative and results live in `notebooks/00_FinalProject` and the `images/` figures.

## Notes

This was a course final project; the data is public social-media content. Read the full write-up in
`notebooks/00_FinalProject` (also exported to HTML/PDF in the original submission).

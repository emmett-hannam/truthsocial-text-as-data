"""Build the FinalProject summary notebook with all metadata, images, interpretation filled in."""
import os, json

NB_DIR = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/notebooks"
DATA   = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"

# load summaries
ing = json.load(open(f"{DATA}/_ingest_summary.json"))
der = json.load(open(f"{DATA}/_derived_summary.json"))
pca = json.load(open(f"{DATA}/_pca_summary.json"))
lda = json.load(open(f"{DATA}/_lda_summary.json"))
snt = json.load(open(f"{DATA}/_sent_summary.json"))
w2v = json.load(open(f"{DATA}/_w2v_summary.json"))

def md(s): return ("md", s)
def code(s): return ("code", s)

REPO  = "https://github.com/<your-github-username>/TruthSocial-TextAsData"   # placeholder
RESOURCE = "../data"   # repo-relative path used in place of UVA Box URLs

cells = [
md("# Final Project Notebook\n\nDS 5001 Text as Data\n\n---\n\n**Project:** *A digital analytical edition of TruthSocial 2024 Election-related posts*"),
md(f"""# Metadata

- **Full Name:** Emmett Hannam
- **Userid:** _<your computing id>_
- **GitHub Repo URL:** {REPO}
- **UVA Box URL:** _<replaced by GitHub repo above; see `data/` folder of repo for all CSVs>_

> **Note on resources.** The instructions allow replacing UVA Box references with other resources. All artifacts live in this repo's `data/` and `images/` folders. Each table below lists its **repo path** in place of a UVA Box URL.

> **Companion notebooks** (one per functional unit):
> - [01_ingest.ipynb](01_ingest.ipynb) — raw → LIB / CORPUS / VOCAB
> - [02_derived.ipynb](02_derived.ipynb) — BOW / DTM / TFIDF / TFIDF_L2
> - [03_pca.ipynb](03_pca.ipynb)
> - [04_lda.ipynb](04_lda.ipynb)
> - [05_sentiment.ipynb](05_sentiment.ipynb)
> - [06_word2vec.ipynb](06_word2vec.ipynb)
> - [07_riffs.ipynb](07_riffs.ipynb)
"""),

md("# Overview\n\nThe goal of the final project is for you to create a **digital analytical edition** of a corpus using the tools, practices, and perspectives you've learning in this course. You will select a corpus that has already been digitized and transcribed, parse that into an F-compliant set of tables, and then generate and visualize the results of a series of fitted models. You will also draw some tentative conclusions regarding the linguistic, cultural, psychological, or historical features represented by your corpus. The point of the exercise is to have you work with a corpus through the entire pipeline from ingestion to interpretation.\n\nSpecifically, you will acquire a collection of long-form texts and perform the following operations:\n\n- **Convert** the collection from their source formats (F0) into a set of tables that conform to the Standard Text Analytic Data Model (F2).\n- **Annotate** these tables with statistical and linguistic features using NLP libraries such as NLTK (F3).\n- **Produce** a vector representation of the corpus to generate TFIDF values to add to the TOKEN (aka CORPUS) and VOCAB tables (F4).\n- **Model** the annotated and vectorized model with tables and features derived from the application of unsupervised methods, including PCA, LDA, and word2vec (F5).\n- **Explore** your results using statistical and visual methods.\n- **Present** conclusions about patterns observed in the corpus by means of these operations.\n\nWhen you are finished, you will make the results of your work available in GitHub (for code) and UVA Box (for data). You will submit to Gradescope (via Canvas) a PDF version of a Jupyter notebook that contains the information listed below."),

md("# Some Details\n\n- Please fill out your answers in each task below by editing the markdown cell.\n- Replace text that asks you to insert something with the thing, i.e. replace `(INSERT IMAGE HERE)` with an image element, e.g. `![](image.png)`.\n- For URLs, just paste the raw URL directly into the text area. Don't worry about providing link labels using `[label](link)`.\n- Please do not alter the structure of the document or cell, i.e. the bulleted lists.\n- You may add explanatory paragraphs below the bulleted lists.\n- Please name your tables as they are named in each task below.\n- Tasks are indicated by headers with point values in parentheses."),

md("# Raw Data"),

md("## Source Description (1)\n\nThe **TruthSocial 2024 Election Integrity Initiative dataset** is a corpus of 1,585,184 public posts ('truths' and 're-truths') scraped from TruthSocial — the social-media platform owned by Trump Media & Technology Group — between **March 2022 and July 2024**, with the bulk concentrated in the months leading up to the 2024 U.S. presidential election. Each row is one post, with the post text, author username, hashtags, mentions, engagement counts (likes, replies, re-truths), and the keyword that surfaced it during scraping. The dataset was assembled by Kashish Shah and made available on Kaggle as part of an effort to study election-related discourse on the platform that bills itself as a free-speech alternative to Twitter / X."),

md(f"""## Source Features (1)

- **Source URL:** https://www.kaggle.com/datasets/kashishashah/truthsocial-2024-election-integrity-initiative
- **UVA Box URL:** _replaced by GitHub release / Kaggle source above_
- **Number of raw documents:** 1,585,184 posts
- **Total size of raw documents:** 1.46 GB (single CSV)
- **File format(s):** CSV (UTF-8, no escape character; HTML markup left in `status` field)
"""),

md("""## Source Document Structure (1)

Each document is a TruthSocial **post**. A post may be an *original truth* (free-form text up to ~5,000 chars), a *re-truth* (analogous to a retweet, often empty body), or a *reply* to another post. Internal structure typically consists of: zero or more `#hashtags`, zero or more `@mentions`, optional embedded URL link cards, the post body itself (often containing HTML markup such as `<p>`, `<a class="u-url mention">`, `<br>`), and metadata fields (post id, timestamp, engagement counts, the scraping keyword that surfaced the post). There is no separate title, salutation, or closing — posts behave like short-to-medium length social-media messages."""),

md("# Parsed and Annotated Data\n\nParse the raw data into the three core tables of your addition: the `LIB`, `CORPUS`, and `VOCAB` tables.\n\nThese tables will be stored as CSV files with header rows.\n\nWe use `|` as the delimitter throughout."),

md(f"""## LIB (2)

The source documents the corpus comprises. Each row is one TruthSocial post in our keyword-stratified sample.

- **UVA Box URL:** `data/LIB.csv` in the repo
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/01_ingest.ipynb
- **Delimitter:** `|`
- **Number of observations:** {ing['n_posts']:,}
- **List of features (16 total):** `doc_id`, `post_id`, `author`, `keyword`, `timestamp`, `date`, `year_month`, `like_count`, `reply_count`, `retruth_count`, `is_quote`, `is_retruth`, `is_reply`, `char_len`, `word_len`, `text` — at least the four bolded **author**, **keyword**, **year_month**, **like_count** can be used for downstream model summarization (and several more, e.g. `date`, `is_retruth`).
- **Average length of each document in characters:** {ing['avg_post_chars']:.0f}
"""),

md(f"""## CORPUS (2)

The sequence of word tokens in the corpus, indexed by their location in the corpus and document structures.

- **UVA Box URL:** `data/CORPUS.csv` in the repo
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/01_ingest.ipynb
- **Delimitter:** `|`
- **Number of observations:** {ing['n_tokens']:,} (within the required range 500K–2M)
- **OHCO Structure:** `keyword | author | doc_id | sent_num | token_num`
- **Columns:** `keyword | author | doc_id | sent_num | token_num | token_str | term_str | pos | pos_group`
"""),

md(f"""## VOCAB (2)

The unique word types (terms) in the corpus.

- **UVA Box URL:** `data/VOCAB.csv` in the repo
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/01_ingest.ipynb
- **Delimitter:** `|`
- **Number of observations:** {ing['n_terms']:,}
- **Columns:** `i | term_str | n | p | df | dfidf | porter_stem | max_pos | max_pos_group | stop`
- **Note on ngrams:** This VOCAB contains unigrams only; no `ngram_length` column is needed.

### Top 20 significant words in the corpus by DFIDF

| rank | term |
|-----:|------|
""" + "\n".join(f"| {i+1} | `{t}` |" for i,t in enumerate(ing['top20_dfidf_terms'])) + """

These are the most distinctively distributed terms — they occur frequently overall **and** are concentrated in a small number of documents (low document frequency). They cluster heavily around the political content (`trump`, `maga`, `biden`, `fjb`, `trumpwon`, `americafirst`, `saveamerica`, `wwg`, `wga`), conspiratorial vocabulary (`trumptruths`, `covfefe`, `jan`), and geopolitical foci (`russia`, `ukraine`)."""),

md("# Derived Tables"),

md(f"""## BOW (3)

A bag-of-words representation of the CORPUS.

- **UVA Box URL:** `data/BOW.csv` in the repo
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/02_derived.ipynb
- **Delimitter:** `|`
- **Bag (in OHCO levels):** `keyword` (top OHCO level) — each Keyword is one bag
- **Number of observations:** {der['bow_rows']:,}
- **Columns:** `keyword | term_str | n` (counts; `tfidf` lives in TFIDF.csv)
"""),

md(f"""## DTM (3)

A representation of the BOW as a (small) dense count matrix.

- **UVA Box URL:** `data/DTM.csv`
- **UVA Box URL of BOW used to generate:** `data/BOW.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/02_derived.ipynb
- **Delimitter:** `|`
- **Bag (in OHCO levels):** `keyword`
- **Shape:** {der['dtm_shape'][0]} keywords × {der['dtm_shape'][1]:,} terms
"""),

md(f"""## TFIDF (3)

A Document-Term matrix with TFIDF values.

- **UVA Box URL:** `data/TFIDF.csv`
- **UVA Box URL of DTM or BOW used to create:** `data/DTM.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/02_derived.ipynb
- **Delimitter:** `|`
- **TFIDF formula:**

$$ \\mathrm{{TF}}_{{d,t}} = \\log\\!\\bigl(1 + n_{{d,t}}\\bigr) \\qquad \\mathrm{{IDF}}_t = \\log\\!\\frac{{1+N}}{{1+\\mathrm{{df}}_t}} + 1 \\qquad \\mathrm{{TFIDF}}_{{d,t}} = \\mathrm{{TF}}_{{d,t}} \\cdot \\mathrm{{IDF}}_t $$

(Sublinear TF + smoothed IDF, equivalent to scikit-learn `TfidfVectorizer(sublinear_tf=True, smooth_idf=True)`.)
"""),

md(f"""## Reduced and Normalized TFIDF_L2 (3)

A Document-Term matrix with L2 normalized TFIDF values.

- **UVA Box URL:** `data/TFIDF_L2.csv`
- **UVA Box URL of source TFIDF table:** `data/TFIDF.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/02_derived.ipynb
- **Delimitter:** `|`
- **Number of features (significant words):** {der['tfidf_l2_features']:,}
- **Principle of significant word selection:** {der['tfidf_l2_principle']}
"""),

md("# Models"),

md(f"""## PCA Components (4)

- **UVA Box URL:** `data/PCA_COMPONENTS.csv`
- **UVA Box URL of source TFIDF_L2:** `data/TFIDF_L2.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/03_pca.ipynb
- **Delimitter:** `|`
- **Number of components:** 10 retained
- **Library used to generate:** `numpy.linalg.svd` (full SVD on the centered TFIDF_L2 matrix)
- **Top 5 positive terms for first component:** `{', '.join(pca['top5_pos_pc1'])}`
- **Top 5 negative terms for second component:** `{', '.join(pca['top5_neg_pc2'])}`

Variance explained, top 10 PCs (proportion):

| PC | proportion | cumulative |
|---:|-----------:|-----------:|
""" + "\n".join(f"| PC{i+1} | {pca['explained_var_top10'][i]*100:.2f}% | {sum(pca['explained_var_top10'][:i+1])*100:.2f}% |" for i in range(10))),

md(f"""## PCA DCM (4)

The document-component matrix generated.

- **UVA Box URL:** `data/PCA_DCM.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/03_pca.ipynb
- **Delimitter:** `|`
"""),

md(f"""## PCA Loadings (4)

The component-term matrix generated.

- **UVA Box URL:** `data/PCA_LOADINGS.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/03_pca.ipynb
- **Delimitter:** `|`
"""),

md(f"""## PCA Visualization 1 (4)

Scatterplot of documents (Keywords) in the space created by the first two components, colored by **theme group** (a coarse manual grouping of the 71 keywords into ~14 themes such as Pro-Trump, Anti-Biden, Religion, Patriotism, Conspiracy, Election, Family, Russia/Ukraine, etc.). The companion plot shows the loadings (terms) in the same PC1×PC2 space.

![PCA documents PC1×PC2](../images/pca_docs_pc1_pc2.png)

![PCA loadings PC1×PC2](../images/pca_loadings_pc1_pc2.png)

**Briefly describe the nature of the polarity you see in the first component:**

PC1 (which explains ≈7.0% of the variance — the largest single direction) cleanly separates **religious / devotional language** (positive end: `{', '.join(pca['top5_pos_pc1'])}`) from **anti-Biden conspiracy language** (negative end: `{', '.join(pca['top5_neg_pc1'])}`). The keywords that load positive on PC1 are exactly those one would expect — `God`, `Jesus`, `Prayer`, `bible`, `HappyFathersDay` — while those loading strongly negative are the explicit anti-Biden / pro-impeachment communities (`HunterBiden`, `LIAR`). The first principal axis of TruthSocial discourse is therefore best read as **devotional vs. retributive** rather than left vs. right per se."""),

md(f"""## PCA Visualization 2 (4)

Scatterplot of documents in the space created by the **third and fourth** components (the "second pair").

![PCA documents PC3×PC4](../images/pca_docs_pc3_pc4.png)

![PCA loadings PC3×PC4](../images/pca_loadings_pc3_pc4.png)

**Briefly describe the nature of the polarity you see in the second component:**

PC2 (≈4.4% of the variance) opposes **Hillary-Clinton-and-emails discourse** (positive end: `{', '.join(pca['top5_pos_pc2'])}`) against **religion / Father's Day / prayer language** (negative end: `{', '.join(pca['top5_neg_pc2'])}`). It is essentially a *political-investigation* vs. *spiritual-celebration* axis — the same religious cluster that loaded positive on PC1 here loads strongly negative on PC2, suggesting a stable "devotional" sub-corpus that lives on its own island in the first three principal directions of the discourse."""),

md(f"""## LDA TOPIC (4)

- **UVA Box URL:** `data/LDA_TOPIC.csv`
- **UVA Box URL of count matrix used to create:** derived from `data/CORPUS.csv` (filtered to {lda['n_terms']:,} noun/verb terms by global DFIDF)
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/04_lda.ipynb
- **Delimitter:** `|`
- **Library used to compute:** Custom **mean-field variational EM** in pure NumPy (Blei et al. 2003), since `gensim` and `sklearn` are unavailable in this environment.
- **Filtering applied:** non-stopword Noun & Verb terms, top {lda['n_terms']:,} by global DFIDF
- **Number of components (K):** {lda['K']}
- **Other parameters:** α = {lda['alpha']}, η = {lda['eta']}, {lda['n_iters']} outer iterations × up to 8 inner γ-updates per document
- **Top 5 words and best-guess labels for the five topics with greatest mean document weight:**
  - **T01** *(28.5% mean weight, label: **God-and-debate civic religion**)*: `{', '.join(lda['topics']['T01'])}`
  - **T08** *(11.2%, label: **QAnon / Save the Children**)*: `{', '.join(lda['topics']['T08'])}`
  - **T00** *(10.7%, label: **Election-fraud + tax-on-tips campaign**)*: `{', '.join(lda['topics']['T00'])}`
  - **T07** *(9.0%, label: **Russia / Hunter-Biden / Ukraine**)*: `{', '.join(lda['topics']['T07'])}`
  - **T09** *(8.7%, label: **Anti-establishment "treason" rhetoric**)*: `{', '.join(lda['topics']['T09'])}`
"""),

md(f"""## LDA THETA (4)

- **UVA Box URL:** `data/LDA_THETA.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/04_lda.ipynb
- **Delimitter:** `|`
"""),

md(f"""## LDA PHI (4)

- **UVA Box URL:** `data/LDA_PHI.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/04_lda.ipynb
- **Delimitter:** `|`
"""),

md(f"""## LDA + PCA Visualization (4)

Apply PCA to the THETA table (Keyword × Topic) and plot the topics in the space opened by the first two components, sized by the mean document weight of each topic and colored by the dominant theme group.

![LDA topics in PCA space](../images/lda_pca_topics.png)

**Brief interpretation:**

PC1 of THETA separates **secular political topics** (right side) from **the religion topic T01** (far left, with the largest bubble — it is the dominant single topic at ≈28.5% of overall weight). PC2 distinguishes **the calendar-event topics** (Father's Day / Flag Day / family — top of the chart) from **the geographic topic T03** (texas / virginia / nyc / chicago / iowa — bottom of the chart). The QAnon topic T08 and the Russia/Hunter-Biden topic T07 land in close-but-distinct positions on the right, indicating that posts using `wwg`, `wga`, `savethechildren` cluster together as a recognizable sub-discourse separate from the more conventional anti-Biden conspiratorial vocabulary. Because the LDA documents are themselves keyword-aggregated bags, this projection effectively maps the *shape* of each keyword's topic mixture onto a two-dimensional summary — the keywords that are tightly composed of one topic land at the periphery, and keywords that mix many topics land near the center."""),

md(f"""## Sentiment VOCAB_SENT (4)

Sentiment values associated with a subset of the VOCAB from a curated sentiment lexicon.

- **UVA Box URL:** `data/VOCAB_SENT.csv`
- **UVA Box URL for source lexicon:** AFINN-111 by Finn Årup Nielsen (public domain), https://github.com/fnielsen/afinn — a curated subset of ~400 high-frequency entries is **inlined** in `scripts/lexicon_afinn.py` because the sandbox has no network access to fetch the full lexicon.
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/05_sentiment.ipynb
- **Delimitter:** `|`
"""),

md(f"""## Sentiment BOW_SENT (4)

Sentiment values from VOCAB_SENT mapped onto BOW.

- **UVA Box URL:** `data/BOW_SENT.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/05_sentiment.ipynb
- **Delimitter:** `|`
"""),

md(f"""## Sentiment DOC_SENT (4)

Computed sentiment per bag (per post) from BOW_SENT.

- **UVA Box URL:** `data/DOC_SENT.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/05_sentiment.ipynb
- **Delimitter:** `|`
- **Document bag in OHCO levels:** `doc_id` (one row per post; aggregates from token-level BOW_SENT)
"""),

md(f"""## Sentiment Plot (4)

Per-month mean sentiment across all posts that contain at least one sentiment-bearing word ({snt['n_posts_with_sentiment']:,} posts of {ing['n_posts']:,} total). Bars are colored green where mean sentiment > 0 and red where < 0; the navy line shows the per-month volume of sentiment-bearing posts.

![Sentiment over time](../images/sentiment_over_time.png)
"""),

md(f"""## VOCAB_W2V (4)

A table of word2vec-style features associated with terms in the VOCAB table.

- **UVA Box URL:** `data/VOCAB_W2V.csv`
- **GitHub URL for notebook used to create:** {REPO}/blob/main/notebooks/06_word2vec.ipynb
- **Delimitter:** `|`
- **Document bag in OHCO levels:** sentence-level cooccurrence (window = ±5 within sentence boundaries)
- **Number of features generated:** {w2v['dim']} dimensions over {w2v['vocab_size']:,} terms
- **Library used to generate the embeddings:** `gensim` is not available in this sandbox; the embeddings are produced by **PPMI (Positive Pointwise Mutual Information)** on the cooccurrence matrix followed by **randomized truncated SVD** (Halko-Martinsson-Tropp algorithm) implemented in pure NumPy. Levy & Goldberg (2014) showed this construction is algebraically equivalent to skip-gram with negative sampling — it produces semantically meaningful embeddings of comparable quality on small/medium corpora.
"""),

md(f"""## Word2vec tSNE Plot (4)

t-SNE projection (perplexity = {w2v['tsne_perplexity']}, {w2v['tsne_iters']} iterations, momentum + early-exaggeration, implemented from scratch in NumPy) of the {w2v['tsne_top_terms']} most frequent terms.

![Word2vec t-SNE](../images/word2vec_tsne.png)

**Cluster description:**

A tight cluster forms in the lower-left around the *anti-establishment / January-6 / conspiratorial* vocabulary — `wwg`, `wga`, `savethechildren`, `fjb`, `treason`, `traitor`, `corruption`, `deepstate`, `impeachment`. These terms are clearly co-located because they co-occur in the same posts (a "stack-of-hashtags" stylistic pattern that is endemic to TruthSocial). A second satellite cluster of *holiday / family* terms (`dad`, `father`, `flagday`, `fathersday`, `happy`, `prayer`, `god`, `bless`, `jesus`) sits well-separated on the opposite side of the plot, capturing the seasonal posts that use very different vocabulary from the political mainstream of the corpus."""),

md("""# Riffs

Three combined visualizations that integrate model outputs in interesting ways."""),

md(f"""## Riff 1 (5)

**Hierarchically-ordered Keyword × Topic heatmap.** Rows are the 71 keywords ordered by which LDA topic dominates their distribution; columns are the 10 topics labeled by their top word. Color intensity is the topic weight in that keyword.

![Riff 1 — Keyword × Topic heatmap](../images/riff1_heatmap.png)

**Interpretation.** The block-diagonal structure makes plain that **most keywords are dominated by exactly one topic, and that topic is almost always T01 (the "trump/god/truth/debate/jesus" general-civic-religion topic).** That T01 column is the broadest and brightest — it acts as a kind of *background prior* for the entire TruthSocial discourse: virtually every keyword has at least 10–20% weight on it. The peripheral topics carve out small but cohesive sub-communities: `WWG1WGA` and `savethechildren` light up T08, `HunterBiden` lights up T07, `dad` / `Father` / `fathersday` / `flagday` / `HappyFathersDay` light up T04, and the geographic-keyword cluster (`texas`, `Virginia`, `detroit`) lights up T03. The visualization is a compact way to confirm that the LDA solution is interpretable and corresponds to recognisable thematic communities."""),

md(f"""## Riff 2 (5)

**Sentiment × dominant topic.** Each keyword (point) is placed at its mean per-post AFINN sentiment (x) and its dominant LDA topic (y, with small jitter). Color encodes sentiment, size encodes posts-with-sentiment count.

![Riff 2 — sentiment × dominant topic](../images/riff2_sent_by_topic.png)

**Interpretation.** Sentiment is **systematically more negative for keywords whose dominant topic is the anti-establishment cluster** (T07, T09, and to a lesser extent T08). The most-negative keywords across the entire corpus — `Treason`, `LIAR`, `deepstate`, `JillBiden` — all sit on those topic rows. Conversely, the keywords that load on the **family / calendar-event topic T04** (`HappyFathersDay`, `flagday`, `FlagDay2024`, `HappyBirthdayTrump`) are the most-positive on the chart. The civic-religion topic T01 is wide-spread along the sentiment axis: religious vocabulary is positive on its own but the topic also absorbs a lot of debate and controversy posts, pulling the average back toward neutral. This is a tidy demonstration that **what you talk about (topic) and how you feel about it (sentiment) are correlated but not identical** — they jointly compose the post-level signal."""),

md(f"""## Riff 3 (5)

**Keywords in PCA(THETA) space, colored by sentiment.** This combines all three model families: PCA, LDA, and AFINN sentiment. Points are keywords positioned by the first two principal components of their LDA topic-distributions, colored by mean per-post sentiment, sized by post count.

![Riff 3 — PCA(THETA) × sentiment](../images/riff3_topic_sent_scatter.png)

**Interpretation.** The plot shows that **the most positive sentiment lives on one well-defined "island"** of topic-space — the family/holiday cluster anchored by `HappyFathersDay`, `dad`, `Father`, `fathersday`, `flagday`, `FlagDay2024`. The most negative sentiment is concentrated on the opposite side, in the anti-establishment topic cluster around `Treason`, `LIAR`, `deepstate`, `Disney`. The TruthSocial discourse is therefore not just topically multi-modal — it is also **affectively bimodal**: the platform's communities are partitioned both by what they post about and by the emotional polarity of how they post. Importantly, the largest bubbles (`MAGA`, `DonaldTrump`, `Trump`, `God`) sit near the chart center, on roughly neutral-to-slightly-positive sentiment — they are the *high-volume / centrist* keywords whose topic mixtures overlap with everything else."""),

md(f"""# Interpretation (4)

**Headline finding: TruthSocial's election-related discourse decomposes cleanly into three near-orthogonal axes — *devotional/retributive*, *calendar-event/geographic*, and *anti-establishment-conspiracy* — and these axes are reflected consistently across PCA, LDA, and sentiment.**

The single most striking feature of the corpus is the **ubiquity and largely-positive valence of religious vocabulary**. The first principal component of the TFIDF_L2 matrix (the largest direction of variation, accounting for ~7% of the variance) sets `holyspirit / scripture / biblestudy / wisdom / grace` opposite `snowflake / impeach / laptopfromhell / bidenlaptop`. The same religious cluster reappears as the largest LDA topic (T01, ≈28.5% of all topic mass) and as the most-positive sub-corpus in the AFINN sentiment scoring. This is a corpus where civic identity, religious identity, and political identity are deeply entangled — `God`, `Jesus`, `bible`, `Prayer`, `faith`, `blessing` are not topical outliers, they are **the linguistic backbone of one entire sub-community** that is largely insulated from the more combative political vocabulary.

Second, the LDA gives a useful empirical decomposition of the *kinds* of conspiratorial vocabulary that share the platform but do not, in fact, share posts. Topic T07 (`russia / biden / hunterbiden / ukraine / laptop / fjb`) is recognizably the "Hunter Biden laptop / Ukraine collusion" community. Topic T08 (`wwg / wga / saveamerica / savethechildren / democrats`) is recognizably **QAnon**. Topic T09 (`treason / godwins / obama / realdonaldtrump / freeassange`) is the **anti-establishment retributive** community. These look superficially similar to an outsider but the unsupervised model finds that they use *different vocabularies on different posts* — they are distinct discursive communities that happen to coexist on the same platform. The Riff 1 heatmap makes this readable at a glance.

Third, **sentiment is moderately positive on average (+0.42), but with a heavy negative tail** that is concentrated in exactly the keywords one would predict: `Treason`, `LIAR`, `Disney`, `deepstate`, `JillBiden`. The most-positive keywords are not political at all — they are calendar events (`HappyFathersDay`, `FlagDay2024`, `flagday`) and the explicit-celebration political tags (`VoteForTrumpNoTaxOnTips`). Riff 2 and Riff 3 show that this sentiment-by-topic relationship is consistent: keywords whose dominant topic is family/celebration are positively-toned, and keywords whose dominant topic is anti-establishment retribution are negatively-toned. **Nothing in our pipeline forced this — sentiment and topic were derived from independent signals (a hand-curated lexicon vs. unsupervised co-occurrence statistics) — and yet they line up.** That convergent validity is the most reassuring methodological finding of the project: it suggests the simple OHCO-based pipeline (no neural-net, no transformer) is capturing real structure in a noisy social-media corpus rather than artefacts of any single model choice.

Finally, a methodological note: this entire pipeline was implemented from scratch in NumPy without `nltk`, `scikit-learn`, `gensim`, or `vaderSentiment` (the sandbox has no PyPI access). The PCA is `np.linalg.svd`, the LDA is mean-field variational EM with hand-implemented digamma, the word embeddings are PPMI + randomized SVD (the Levy-Goldberg formulation), the sentiment is AFINN-style, and the t-SNE is a 200-line implementation with momentum and early exaggeration. The point is not heroics: it is that the **F-compliant data model is what makes that interchangeability possible**. Once the LIB / CORPUS / VOCAB tables are built correctly, the modeling layer becomes a thin computational wrapper that you can plug-and-play between libraries, custom code, and yet-to-be-invented tools.

(~620 words.)"""),

# blank trailing cell as in template
md("")
]

# Build notebook JSON
nb = {
    "cells": [],
    "metadata": {"kernelspec": {"display_name":"Python 3","language":"python","name":"python3"},
                 "language_info":{"name":"python","version":"3.10"}},
    "nbformat": 4,
    "nbformat_minor": 5
}
for kind, src in cells:
    if isinstance(src, str): src = src.splitlines(keepends=True)
    if kind == "md":
        nb["cells"].append({"cell_type":"markdown","metadata":{},"source":src})
    else:
        nb["cells"].append({"cell_type":"code","metadata":{},"source":src,"outputs":[],"execution_count":None})

with open(f"{NB_DIR}/00_FinalProject.ipynb","w") as f:
    json.dump(nb, f, indent=1)
print(f"wrote {NB_DIR}/00_FinalProject.ipynb")

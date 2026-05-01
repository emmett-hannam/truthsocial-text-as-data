"""
Rebuild 01_ingest.ipynb, 04_lda.ipynb, 06_word2vec.ipynb using proper libraries
(nltk, scikit-learn, gensim) instead of from-scratch implementations.

These notebooks are designed to be executed once on the user's local machine after
`pip install nltk scikit-learn gensim afinn pandas matplotlib seaborn`. They will
overwrite the data tables (CORPUS, VOCAB, LDA_*, VOCAB_W2V) with library-quality
output.
"""
import os, json

NB_DIR = "/sessions/sleepy-hopeful-ramanujan/mnt/TS/GITHUB/notebooks"

def nb(cells):
    out = {
        "cells": [],
        "metadata": {"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                     "language_info":{"name":"python","version":"3.10"}},
        "nbformat": 4, "nbformat_minor": 5
    }
    for kind, source in cells:
        if isinstance(source, str): source = source.splitlines(keepends=True)
        if kind == "md":
            out["cells"].append({"cell_type":"markdown","metadata":{},"source":source})
        else:
            out["cells"].append({"cell_type":"code","metadata":{},"source":source,"outputs":[],"execution_count":None})
    return out

def write_nb(path, cells):
    with open(path,"w") as f:
        json.dump(nb(cells), f, indent=1)
    print("wrote", path)

# =============================================================================
# 01_ingest.ipynb — uses nltk for tokenization, POS tagging, Porter stemming
# =============================================================================
ingest = [
("md", """# 01 — Ingestion: LIB, CORPUS, VOCAB

Ingest the **TruthSocial 2024 Election Integrity Initiative dataset** (Kaggle, ~1.58M posts) into the F-compliant text-analytic data model using NLTK.

**Pipeline**

1. Stream the 1.46 GB raw CSV in chunks; keyword-stratified sample of ~27K posts (~600 per keyword).
2. Vectorized HTML/entity/URL stripping.
3. Sentence + word tokenization with NLTK's `sent_tokenize` and `word_tokenize`.
4. POS tagging with NLTK's averaged-perceptron tagger (`pos_tag`).
5. Porter stemming with NLTK's `PorterStemmer`.

**OHCO**: Keyword > Author > Post > Sentence > Token

**Outputs** (pipe-delimited):
- `data/LIB.csv` — one row per post (~26,913 posts, 16 columns)
- `data/CORPUS.csv` — one row per token (>500K tokens)
- `data/VOCAB.csv` — one row per term

**Setup** (run once locally):
```bash
pip install nltk pandas numpy
python -c "import nltk; nltk.download(['punkt','averaged_perceptron_tagger','stopwords'])"
```
"""),
("code", """import os, re, time, json
import numpy as np, pandas as pd
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer
from nltk import pos_tag
from nltk.corpus import stopwords

# Make sure NLTK data is downloaded (idempotent)
for pkg in ['punkt','punkt_tab','averaged_perceptron_tagger','averaged_perceptron_tagger_eng','stopwords']:
    try: nltk.data.find(pkg)
    except LookupError: nltk.download(pkg, quiet=True)

DATA = '../data'
RAW  = '/path/to/TruthSocial_2024_ElectionDataset.csv'  # update for your environment
USECOLS = ['external_id','timestamp','author_username','status','Keyword',
           'like_count','reply_count','retruth_count','is_quote','is_retruth','is_reply']
"""),
("md", "## Stage 1 — Stratified sample of ~600 posts/keyword"),
("code", """TARGET=20_000; PER_KW=600
parts=[]; kw_counts={}
for ck in pd.read_csv(RAW, usecols=USECOLS, low_memory=False, chunksize=100_000):
    ck = ck[ck['status'].notna() & (ck['status'].astype(str).str.strip().str.len() > 5)]
    keep=[]
    for kw, sub in ck.groupby('Keyword'):
        cur = kw_counts.get(kw,0); need = max(0, PER_KW-cur)
        if need>0:
            take = sub.sample(min(len(sub), need), random_state=42)
            keep.append(take); kw_counts[kw] = cur + len(take)
    if keep:
        parts.append(pd.concat(keep, ignore_index=True))
    if sum(kw_counts.values()) >= TARGET: break
df = pd.concat(parts, ignore_index=True)
print('sampled', len(df), 'posts across', len(kw_counts), 'keywords')
"""),
("md", "## Stage 2 — Build LIB"),
("code", """df['doc_id'] = np.arange(len(df))
df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
df['date'] = df['timestamp'].dt.date.astype(str)
df['year_month'] = df['timestamp'].dt.strftime('%Y-%m')
df['text'] = df['status'].astype(str)
df['char_len'] = df['text'].str.len()
df['word_len'] = df['text'].str.split().str.len()
LIB = df[['doc_id','external_id','author_username','Keyword','timestamp','date','year_month',
          'like_count','reply_count','retruth_count','is_quote','is_retruth','is_reply',
          'char_len','word_len','text']].rename(columns={'author_username':'author','Keyword':'keyword','external_id':'post_id'})
LIB.to_csv(f'{DATA}/LIB.csv', sep='|', index=False)
LIB.head()
"""),
("md", "## Stage 3 — HTML cleanup + NLTK tokenization"),
("code", """HTML_RE  = re.compile(r'<[^>]+>')
ENTITY_RE= re.compile(r'&[a-z]+;|&#\\d+;')
URL_RE   = re.compile(r'https?://\\S+|www\\.\\S+')

def clean(s):
    s = HTML_RE.sub(' ', s)
    s = ENTITY_RE.sub(' ', s)
    s = URL_RE.sub(' ', s)
    return s

# Tokenize each post into sentences and words using NLTK
records = []
for kw, author, doc_id, txt in zip(LIB['keyword'], LIB['author'], LIB['doc_id'], LIB['text']):
    cleaned = clean(str(txt))
    for s_idx, sent in enumerate(sent_tokenize(cleaned)):
        for t_idx, tok in enumerate(word_tokenize(sent)):
            if not re.match(r'^[A-Za-z][A-Za-z\\-\\']{1,}$', tok): continue  # skip punct/numbers
            records.append((kw, author, doc_id, s_idx, t_idx, tok))
print('tokens:', len(records))
"""),
("md", "## Stage 4 — POS tagging with NLTK averaged-perceptron tagger\\n\\nNLTK's `pos_tag` returns Penn Treebank tags. We map those to coarse Universal-style groups."),
("code", """# Process tokens in batches per (doc_id, sent_num) so pos_tag has sentence context.
from collections import defaultdict
sent_groups = defaultdict(list)
for r in records:
    sent_groups[(r[2], r[3])].append(r)

POS_GROUP = {  # Penn Treebank -> coarse group
    'NN':'Noun','NNS':'Noun','NNP':'Noun','NNPS':'Noun',
    'VB':'Verb','VBD':'Verb','VBG':'Verb','VBN':'Verb','VBP':'Verb','VBZ':'Verb','MD':'Verb',
    'JJ':'Adjective','JJR':'Adjective','JJS':'Adjective',
    'RB':'Adverb','RBR':'Adverb','RBS':'Adverb','WRB':'Adverb',
    'PRP':'Pronoun','PRP$':'Pronoun','WP':'Pronoun','WP$':'Pronoun',
    'DT':'Determiner','WDT':'Determiner','PDT':'Determiner',
    'IN':'Preposition','TO':'Preposition','CC':'Conjunction',
    'CD':'Number','SYM':'Punct','POS':'Punct','UH':'Interjection',
    'EX':'Other','FW':'Other','LS':'Other','RP':'Other'
}

tagged_records = []
for (doc_id, sent_num), grp in sent_groups.items():
    tokens = [r[5] for r in grp]
    tags = pos_tag(tokens)  # returns list of (token, pos_tag)
    for r, (tok, tag) in zip(grp, tags):
        kw, author, _, _, t_idx, _ = r
        tagged_records.append((kw, author, doc_id, sent_num, t_idx, tok, tok.lower(),
                               tag, POS_GROUP.get(tag, 'Other')))
print('tagged tokens:', len(tagged_records))
"""),
("md", "## Stage 5 — Build CORPUS"),
("code", """CORPUS = pd.DataFrame(tagged_records, columns=[
    'keyword','author','doc_id','sent_num','token_num','token_str','term_str','pos','pos_group'
])
# Drop residual HTML noise terms
HTML_NOISE = {'nbsp','status-link','mention','class','u-url','href','rel','noopener','noreferrer',
              'target','blank','aria','hashtag','div','span','amp','quot','apos','lt','gt'}
CORPUS = CORPUS[~CORPUS['term_str'].isin(HTML_NOISE) & (CORPUS['term_str'].str.len() >= 2)].reset_index(drop=True)
CORPUS['token_num'] = CORPUS.groupby(['doc_id','sent_num']).cumcount()
CORPUS.to_csv(f'{DATA}/CORPUS.csv', sep='|', index=False)
print('CORPUS rows:', len(CORPUS))
"""),
("md", "## Stage 6 — Build VOCAB with NLTK Porter stemming"),
("code", """stemmer = PorterStemmer()
STOPWORDS = set(stopwords.words('english'))

n_docs = CORPUS['doc_id'].nunique()
term_n = CORPUS['term_str'].value_counts()
df_t   = CORPUS.groupby('term_str')['doc_id'].nunique()
total = int(term_n.sum())
terms = term_n.index.tolist()
n_arr = term_n.values.astype(int)
df_arr = df_t.reindex(terms).values.astype(int)
p_arr = n_arr / total
dfidf = (n_arr / total) * np.log(n_docs / np.maximum(1, df_arr))
stems = [stemmer.stem(t) for t in terms]
pos_mode = (CORPUS.groupby(['term_str','pos']).size().reset_index(name='c')
              .sort_values(['term_str','c'], ascending=[True,False])
              .drop_duplicates('term_str').set_index('term_str')['pos'])
posg_mode = (CORPUS.groupby(['term_str','pos_group']).size().reset_index(name='c')
              .sort_values(['term_str','c'], ascending=[True,False])
              .drop_duplicates('term_str').set_index('term_str')['pos_group'])
VOCAB = pd.DataFrame({'term_str':terms, 'n':n_arr, 'p':p_arr, 'df':df_arr, 'dfidf':dfidf,
                      'porter_stem':stems,
                      'max_pos':[pos_mode.get(t,'NN') for t in terms],
                      'max_pos_group':[posg_mode.get(t,'Noun') for t in terms],
                      'stop':[t in STOPWORDS for t in terms]})
VOCAB = VOCAB.sort_values('n', ascending=False).reset_index(drop=True)
VOCAB['i'] = np.arange(len(VOCAB))
VOCAB = VOCAB[['i','term_str','n','p','df','dfidf','porter_stem','max_pos','max_pos_group','stop']]
VOCAB.to_csv(f'{DATA}/VOCAB.csv', sep='|', index=False)
print('VOCAB rows:', len(VOCAB))
VOCAB.head(20)
"""),
("md", "## Top 20 most-significant terms by DFIDF"),
("code", """VOCAB[~VOCAB['stop']].sort_values('dfidf', ascending=False).head(20)[['term_str','n','df','dfidf']]
"""),
]
write_nb(f"{NB_DIR}/01_ingest.ipynb", ingest)

# =============================================================================
# 04_lda.ipynb — uses scikit-learn LatentDirichletAllocation
# =============================================================================
lda = [
("md", """# 04 — Latent Dirichlet Allocation (scikit-learn)

LDA is fitted with `sklearn.decomposition.LatentDirichletAllocation` using the variational EM algorithm of Blei et al. (2003).

**Setup**
- Document granularity: Keyword (71 documents)
- Vocabulary: top 2,500 non-stopword Noun/Verb terms by global DFIDF
- K = 10 topics, learning_decay = 0.7, max_iter = 30
- Random state fixed for reproducibility

**Setup**:
```bash
pip install scikit-learn pandas numpy
```
"""),
("code", """import numpy as np, pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
DATA = '../data'

CORPUS = pd.read_csv(f'{DATA}/CORPUS.csv', sep='|', low_memory=False)
VOCAB  = pd.read_csv(f'{DATA}/VOCAB.csv',  sep='|', low_memory=False)
keep = VOCAB[(~VOCAB.stop) & (VOCAB.max_pos_group.isin(['Noun','Verb']))]\\
        .sort_values('dfidf', ascending=False).head(2500)['term_str'].tolist()
keep_set = set(keep)
C = CORPUS[CORPUS['term_str'].isin(keep_set)]
DTM = (C.groupby(['keyword','term_str']).size()
        .reset_index(name='n')
        .pivot(index='keyword', columns='term_str', values='n')
        .fillna(0).astype(np.int32))
DTM = DTM.reindex(columns=keep, fill_value=0)
print('DTM_lda:', DTM.shape)
"""),
("md", "## Fit sklearn LatentDirichletAllocation"),
("code", """K = 10
lda_model = LatentDirichletAllocation(
    n_components=K,
    doc_topic_prior=0.5,        # alpha
    topic_word_prior=0.05,      # eta / beta
    learning_method='batch',
    max_iter=30,
    random_state=42,
    n_jobs=-1,
    verbose=1
)
theta = lda_model.fit_transform(DTM.values)   # D x K, normalized
phi   = lda_model.components_                  # K x V (un-normalized)
phi   = phi / phi.sum(axis=1, keepdims=True)   # normalize to per-topic distribution

print('theta:', theta.shape, '  phi:', phi.shape)
print('perplexity:', lda_model.perplexity(DTM.values))
"""),
("md", "## TOPIC, THETA, PHI tables"),
("code", """terms = DTM.columns.tolist(); docs = DTM.index.tolist()
top_words = [[terms[i] for i in np.argsort(phi[k])[::-1][:12]] for k in range(K)]
TOPIC = pd.DataFrame({'topic_id':[f'T{k:02d}' for k in range(K)],
                      'mean_weight': theta.mean(axis=0),
                      'top_words':[', '.join(t) for t in top_words]}).sort_values('mean_weight', ascending=False)
THETA = pd.DataFrame(theta, index=docs, columns=[f'T{k:02d}' for k in range(K)])
PHI   = pd.DataFrame(phi,   index=[f'T{k:02d}' for k in range(K)], columns=terms)

THETA.to_csv(f'{DATA}/LDA_THETA.csv', sep='|')
PHI.to_csv(  f'{DATA}/LDA_PHI.csv',   sep='|')
TOPIC.to_csv(f'{DATA}/LDA_TOPIC.csv', sep='|', index=False)
TOPIC
"""),
("md", "See `../images/lda_pca_topics.png` for the LDA + PCA topic visualization (regenerated by `regenerate.py`)."),
]
write_nb(f"{NB_DIR}/04_lda.ipynb", lda)

# =============================================================================
# 06_word2vec.ipynb — uses gensim Word2Vec
# =============================================================================
w2v = [
("md", """# 06 — Word Embeddings (gensim Word2Vec)

Skip-gram with negative sampling using `gensim.models.Word2Vec`.

**Pipeline**
1. Tokenize the corpus into sentences (one list of tokens per sentence).
2. Train Word2Vec with vector_size=64, window=5, min_count=5, negative=5, epochs=10.
3. Project the top 250 most-frequent terms to 2-D via scikit-learn `TSNE` (perplexity 20).

**Setup**:
```bash
pip install gensim scikit-learn matplotlib pandas numpy
```
"""),
("code", """import numpy as np, pandas as pd
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
DATA = '../data'; IMG = '../images'

CORPUS = pd.read_csv(f'{DATA}/CORPUS.csv', sep='|', low_memory=False)
VOCAB  = pd.read_csv(f'{DATA}/VOCAB.csv',  sep='|', low_memory=False)
print('CORPUS:', len(CORPUS), '  VOCAB:', len(VOCAB))
"""),
("md", "## Build sentence list (each sentence is a list of term strings)"),
("code", """sentences = (CORPUS.groupby(['doc_id','sent_num'])['term_str']
                    .apply(list)
                    .tolist())
print('sentences:', len(sentences), '  example:', sentences[0][:10])
"""),
("md", "## Train gensim Word2Vec (skip-gram with negative sampling)"),
("code", """model = Word2Vec(
    sentences=sentences,
    vector_size=64,
    window=5,
    min_count=5,
    sg=1,            # skip-gram (1) vs CBOW (0)
    negative=5,      # negative-sampling
    epochs=10,
    workers=4,
    seed=42,
)
print('vocab size:', len(model.wv.key_to_index))
"""),
("md", "## VOCAB_W2V table"),
("code", """terms = list(model.wv.key_to_index.keys())
emb = np.vstack([model.wv[t] for t in terms])
VOCAB_W2V = pd.DataFrame(emb, index=terms, columns=[f'd{i:02d}' for i in range(emb.shape[1])])
VOCAB_W2V.index.name = 'term_str'
VOCAB_W2V.to_csv(f'{DATA}/VOCAB_W2V.csv', sep='|')
print('embeddings:', VOCAB_W2V.shape)
"""),
("md", "## t-SNE visualization (sklearn) of top-250 terms"),
("code", """fmap = dict(zip(VOCAB.term_str, VOCAB.n))
top_terms = sorted([t for t in terms if t in fmap], key=lambda t: -fmap[t])[:250]
top_emb = np.vstack([model.wv[t] for t in top_terms])

tsne = TSNE(n_components=2, perplexity=20, n_iter=1000, random_state=42, init='pca')
Y = tsne.fit_transform(top_emb)

plt.figure(figsize=(13, 9))
plt.scatter(Y[:,0], Y[:,1], s=18, alpha=0.55, color='darkblue')
for i, t in enumerate(top_terms):
    plt.annotate(t, (Y[i,0], Y[i,1]), fontsize=8, alpha=0.85)
plt.title(f'gensim Word2Vec embeddings projected by t-SNE (top {len(top_terms)} terms)')
plt.xlabel('t-SNE 1'); plt.ylabel('t-SNE 2'); plt.tight_layout()
plt.savefig(f'{IMG}/word2vec_tsne.png', dpi=120, bbox_inches='tight')
print('saved')
"""),
]
write_nb(f"{NB_DIR}/06_word2vec.ipynb", w2v)

print("\\nAll three notebooks rewritten with library-based code.")

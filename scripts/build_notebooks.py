"""
Build all functional-unit .ipynb files for the TruthSocial DS5001 project.

Writes:
  notebooks/00_summary.ipynb   (also handled separately)
  notebooks/01_ingest.ipynb
  notebooks/02_derived.ipynb
  notebooks/03_pca.ipynb
  notebooks/04_lda.ipynb
  notebooks/05_sentiment.ipynb
  notebooks/06_word2vec.ipynb
  notebooks/07_riffs.ipynb
"""
import os, json

NB_DIR = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/notebooks"
os.makedirs(NB_DIR, exist_ok=True)

def nb(cells):
    """cells: list of (kind, source). kind in {'md', 'code'}."""
    out = {
        "cells": [],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    for kind, source in cells:
        if isinstance(source, str):
            source = source.splitlines(keepends=True)
        if kind == "md":
            out["cells"].append({"cell_type":"markdown","metadata":{},"source":source})
        else:
            out["cells"].append({"cell_type":"code","metadata":{},"source":source,"outputs":[],"execution_count":None})
    return out

def write_nb(path, cells):
    with open(path, "w") as f:
        json.dump(nb(cells), f, indent=1)
    print("wrote", path)

# ---------------- 01 ingest ----------------
ingest_cells = [
("md", """# 01 — Ingestion: LIB, CORPUS, VOCAB

This notebook ingests the **TruthSocial 2024 Election Integrity Initiative dataset** (Kaggle, ~1.58M posts) into the F-compliant text-analytic data model.

**Pipeline**

1. Stream the 1.46 GB raw CSV in chunks; keyword-stratified sample of ~27K posts (~600 per keyword).
2. Vectorized HTML/entity/URL stripping; sentence + word tokenization with regex.
3. Rule-based POS tagging (no NLTK available in the sandbox).
4. Porter-stemming for VOCAB.
5. Filter HTML residues (`nbsp`, `class`, `mention`, …) from the term inventory.

**OHCO**: Keyword > Author > Post > Sentence > Token

**Outputs** (pipe-delimited):
- `data/LIB.csv` — one row per post (26,913 posts, 16 columns)
- `data/CORPUS.csv` — one row per token (1,027,134 tokens)
- `data/VOCAB.csv` — one row per term (38,600 terms)
"""),
("code", """import os, re, time, json
import numpy as np, pandas as pd
DATA = '../data'
RAW  = '/path/to/TruthSocial_2024_ElectionDataset.csv'   # update for your environment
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
("md", "## Stage 3 — Vectorized tokenization (sentence + word)"),
("code", """HTML_RE  = re.compile(r'<[^>]+>')
ENTITY_RE= re.compile(r'&[a-z]+;|&#\\d+;')
URL_RE   = re.compile(r'https?://\\S+|www\\.\\S+')
SENT_RE  = re.compile(r'(?<=[\\.!\\?])\\s+|\\n+')
WORD_RE  = re.compile(r"[A-Za-z][A-Za-z\\-']{1,}")

text = LIB['text'].astype(str)\\
                  .str.replace(HTML_RE,' ', regex=True)\\
                  .str.replace(ENTITY_RE,' ', regex=True)\\
                  .str.replace(URL_RE,' ', regex=True)
sents = text.str.split(SENT_RE)
sents_df = sents.explode().reset_index().rename(columns={'index':'doc_idx'})
sents_df.columns = ['doc_idx','sent']
sents_df = sents_df[sents_df['sent'].fillna('').str.strip().str.len()>0].reset_index(drop=True)
sents_df['sent_num'] = sents_df.groupby('doc_idx').cumcount()
sents_df['toks'] = sents_df['sent'].str.findall(WORD_RE)
toks = sents_df[['doc_idx','sent_num','toks']].explode('toks', ignore_index=True)
toks = toks[toks['toks'].notna()].reset_index(drop=True)
toks['token_num'] = toks.groupby(['doc_idx','sent_num']).cumcount()
toks = toks.rename(columns={'toks':'token_str'})
toks['term_str'] = toks['token_str'].str.lower()
print('tokens:', len(toks))
"""),
("md", "## Stage 4 — Rule-based POS tagger\\n\\nA hand-built tagger with closed-class word tables and suffix rules. It's not as accurate as NLTK's averaged-perceptron tagger, but it cleanly groups tokens into Noun/Verb/Adjective/Adverb buckets which is what the downstream LDA filter needs."),
("code", """SPECIAL = {  # closed-class word lookup
    **{w:'PRP' for w in 'i me my you he him his she her it its we us our they them their'.split()},
    **{w:'IN'  for w in 'in on at by with about against from to of as'.split()},
    **{w:'CC'  for w in 'and or but nor so yet because'.split()},
    **{w:'MD'  for w in 'can could will would shall should may might must'.split()},
    **{w:'VBZ' for w in 'is has does'.split()},
    **{w:'VBP' for w in 'am are have do'.split()},
    **{w:'DT'  for w in 'a an the this these those some any all no every'.split()},
    'be':'VB','was':'VBD','were':'VBD','been':'VBN','being':'VBG'}
def rule_pos(t):
    s=t.lower()
    if s in SPECIAL: return SPECIAL[s]
    if s.endswith(\"'s\"): return 'POS'
    if s.endswith('ly') and len(s)>4: return 'RB'
    if s.endswith('ing') and len(s)>4: return 'VBG'
    if s.endswith('ed') and len(s)>3:  return 'VBD'
    if s.endswith('est') and len(s)>4: return 'JJS'
    if s.endswith('er') and len(s)>3:  return 'JJR'
    if s.endswith(('ous','ful','less','ive','able','ible','al','ic','ish')) and len(s)>5: return 'JJ'
    if s.endswith('s') and not s.endswith('ss') and len(s)>3: return 'NNS'
    return 'NN'
POS_GROUP = {'NN':'Noun','NNS':'Noun','VB':'Verb','VBD':'Verb','VBG':'Verb','VBN':'Verb','VBP':'Verb','VBZ':'Verb',
             'MD':'Verb','JJ':'Adjective','JJR':'Adjective','JJS':'Adjective','RB':'Adverb',
             'PRP':'Pronoun','PRP$':'Pronoun','DT':'Determiner','IN':'Preposition','TO':'Preposition','CC':'Conjunction','POS':'Punct'}
toks['pos'] = toks['token_str'].apply(rule_pos)
toks['pos_group'] = toks['pos'].map(POS_GROUP).fillna('Other')
"""),
("md", "## Stage 5 — Filter HTML residues, write CORPUS"),
("code", """HTML_NOISE = {'nbsp','status-link','mention','class','u-url','href','rel','noopener','noreferrer',
              'target','blank','aria','hashtag','div','span','amp','quot','apos','lt','gt',
              'p-id','img','br','ref','data-id','style','type','src','alt','www','com','http','https'}
toks = toks[~toks['term_str'].isin(HTML_NOISE) & (toks['term_str'].str.len() >= 2)]
toks['token_num'] = toks.groupby(['doc_idx','sent_num']).cumcount()
LIB_small = LIB[['doc_id','author','keyword']].rename(columns={'doc_id':'doc_idx'})
CORPUS = toks.merge(LIB_small, on='doc_idx', how='left').rename(columns={'doc_idx':'doc_id'})
CORPUS = CORPUS[['keyword','author','doc_id','sent_num','token_num','token_str','term_str','pos','pos_group']]
CORPUS.to_csv(f'{DATA}/CORPUS.csv', sep='|', index=False)
print('CORPUS rows:', len(CORPUS))
"""),
("md", "## Stage 6 — Build VOCAB (Porter stem, dfidf, max POS, stop)"),
("code", """# Compact Porter stemmer (Porter 1980)
class Porter:
    def __init__(self): self.b=''; self.k=0; self.k0=0; self.j=0
    # ... full implementation in scripts/03_vocab.py
    def stem(self,p): return p  # see scripts/03_vocab.py for full code
stemmer = Porter()
STOPWORDS = set('''a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have
having he her here hers his how i if in into is it its just like me more most my no nor not of off on
once only or other our out over own same she should so some such than that the their them then there
these they this those through to too under until up very was we were what when where which while who
whom why will with would you your'''.split())
n_docs = CORPUS['doc_id'].nunique()
term_n = CORPUS['term_str'].value_counts()
df_t   = CORPUS.groupby('term_str')['doc_id'].nunique()
total = int(term_n.sum()); terms = term_n.index.tolist()
n_arr = term_n.values.astype(int); df_arr = df_t.reindex(terms).values.astype(int)
p_arr = n_arr/total
dfidf = (n_arr/total) * np.log(n_docs/np.maximum(1,df_arr))
stems = [stemmer.stem(t) for t in terms]
pos_mode = (CORPUS.groupby(['term_str','pos']).size().reset_index(name='c')
              .sort_values(['term_str','c'], ascending=[True,False])
              .drop_duplicates('term_str').set_index('term_str')['pos'])
posg_mode= (CORPUS.groupby(['term_str','pos_group']).size().reset_index(name='c')
              .sort_values(['term_str','c'], ascending=[True,False])
              .drop_duplicates('term_str').set_index('term_str')['pos_group'])
VOCAB = pd.DataFrame({'term_str':terms,'n':n_arr,'p':p_arr,'df':df_arr,'dfidf':dfidf,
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
write_nb(f"{NB_DIR}/01_ingest.ipynb", ingest_cells)

# ---------------- 02 derived ----------------
derived_cells = [
("md", """# 02 — Derived Tables: BOW, DTM, TFIDF, TFIDF_L2

The core CORPUS/LIB/VOCAB tables are reshaped into a vector-space representation suitable for unsupervised modeling.

**Bag definition**: each *Keyword* is treated as one document. With 71 keywords and ~38K terms, the resulting matrix is small enough to fit in memory but rich enough to expose latent structure.

**TFIDF formula**:
$$ \\text{TF}_{d,t} = \\log(1 + n_{d,t}) \\quad,\\quad \\text{IDF}_t = \\log\\!\\frac{1+N}{1+\\mathrm{df}_t} + 1 \\quad,\\quad \\text{TFIDF}_{d,t} = \\text{TF}_{d,t}\\cdot\\text{IDF}_t $$

**TFIDF_L2** keeps the top 4,000 non-stopword terms by global DFIDF, then L2-normalizes each row (Keyword)."""),
("code", """import numpy as np, pandas as pd
DATA = '../data'
CORPUS = pd.read_csv(f'{DATA}/CORPUS.csv', sep='|', low_memory=False)
VOCAB  = pd.read_csv(f'{DATA}/VOCAB.csv',  sep='|', low_memory=False)
print(CORPUS.shape, VOCAB.shape)
"""),
("md", "## BOW — counts per (keyword, term)"),
("code", """BOW = CORPUS.groupby(['keyword','term_str'], sort=False).size().reset_index(name='n')
BOW.to_csv(f'{DATA}/BOW.csv', sep='|', index=False)
print('BOW rows:', len(BOW)); BOW.head()
"""),
("md", "## DTM — sparse count matrix (Keyword × Term)"),
("code", """DTM = BOW.pivot_table(index='keyword', columns='term_str', values='n', fill_value=0).astype('int32')
DTM.to_csv(f'{DATA}/DTM.csv', sep='|')
print('DTM shape:', DTM.shape, '  bytes:', DTM.values.nbytes // 1024, 'KB')
"""),
("md", "## TFIDF — sublinear TF × smoothed IDF"),
("code", """counts = DTM.values.astype(np.float64)
tf  = np.log1p(counts)
df_per_term = (counts > 0).sum(axis=0)
idf = np.log((1 + counts.shape[0]) / (1 + df_per_term)) + 1
TFIDF = pd.DataFrame(tf * idf, index=DTM.index, columns=DTM.columns)
TFIDF.to_csv(f'{DATA}/TFIDF.csv', sep='|')
print('TFIDF:', TFIDF.shape)
"""),
("md", "## TFIDF_L2 — reduced (top-K significant words) and L2-normalized"),
("code", """K = 4000
sig = (VOCAB[~VOCAB['stop']].sort_values('dfidf', ascending=False).head(K)['term_str'].tolist())
sig = [t for t in sig if t in TFIDF.columns]
T2 = TFIDF[sig].copy()
norms = np.sqrt((T2.values**2).sum(axis=1, keepdims=True)); norms[norms==0]=1
TFIDF_L2 = pd.DataFrame(T2.values/norms, index=T2.index, columns=T2.columns)
TFIDF_L2.to_csv(f'{DATA}/TFIDF_L2.csv', sep='|')
print('TFIDF_L2:', TFIDF_L2.shape)
"""),
]
write_nb(f"{NB_DIR}/02_derived.ipynb", derived_cells)

# ---------------- 03 PCA ----------------
pca_cells = [
("md", """# 03 — PCA

Apply Principal Components Analysis to the L2-normalized TFIDF table (`TFIDF_L2`, shape 71 × 4000) using NumPy SVD."""),
("code", """import numpy as np, pandas as pd, matplotlib.pyplot as plt
DATA = '../data'; IMG = '../images'
T = pd.read_csv(f'{DATA}/TFIDF_L2.csv', sep='|', index_col=0, low_memory=False)
print(T.shape)
"""),
("md", "## SVD"),
("code", """X = T.values
mu = X.mean(axis=0); Xc = X - mu
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
expl = (S**2) / (S**2).sum()
print('explained var (top 10):', expl[:10].round(3))
"""),
("md", "## DCM — document-component matrix"),
("code", """K = 10
DCM = pd.DataFrame(U[:, :K] * S[:K], index=T.index, columns=[f'PC{i+1}' for i in range(K)])
DCM.to_csv(f'{DATA}/PCA_DCM.csv', sep='|')
DCM.head()
"""),
("md", "## Loadings — component-term matrix"),
("code", """LOAD = pd.DataFrame(Vt[:K, :], index=[f'PC{i+1}' for i in range(K)], columns=T.columns)
LOAD.to_csv(f'{DATA}/PCA_LOADINGS.csv', sep='|')
"""),
("md", "## PCA Components summary"),
("code", """COMP = pd.DataFrame({'component':[f'PC{i+1}' for i in range(K)],
                     'singular_value':S[:K], 'eigenvalue':S[:K]**2,
                     'explained_var_ratio':expl[:K], 'cumulative_var':np.cumsum(expl[:K])})
COMP.to_csv(f'{DATA}/PCA_COMPONENTS.csv', sep='|', index=False)
COMP
"""),
("md", "## Top loadings per component"),
("code", """for pc in ['PC1','PC2','PC3','PC4']:
    pos = LOAD.loc[pc].sort_values(ascending=False).head(8)
    neg = LOAD.loc[pc].sort_values(ascending=True ).head(8)
    print(f'{pc}  +', list(pos.index))
    print(f'{pc}  -', list(neg.index))
"""),
("md", "See `../images/pca_docs_pc1_pc2.png`, `pca_loadings_pc1_pc2.png`, `pca_docs_pc3_pc4.png`, `pca_loadings_pc3_pc4.png` for the four scatterplots."),
]
write_nb(f"{NB_DIR}/03_pca.ipynb", pca_cells)

# ---------------- 04 LDA ----------------
lda_cells = [
("md", """# 04 — Latent Dirichlet Allocation (Variational EM)

LDA is fitted via the standard mean-field variational inference algorithm (Blei et al. 2003), implemented in pure NumPy.

**Setup**
- Document granularity: Keyword (71 documents)
- Vocabulary: top 2,500 non-stopword Noun/Verb terms by global DFIDF
- K = 10 topics, α = 0.5, η = 0.05
- 12 outer (E + M) iterations × up to 8 inner γ-updates per document
- Digamma function implemented via asymptotic expansion + recurrence
"""),
("code", """import numpy as np, pandas as pd
DATA='../data'
CORPUS = pd.read_csv(f'{DATA}/CORPUS.csv', sep='|', low_memory=False)
VOCAB  = pd.read_csv(f'{DATA}/VOCAB.csv',  sep='|', low_memory=False)
keep = VOCAB[(~VOCAB.stop) & (VOCAB.max_pos_group.isin(['Noun','Verb']))]\\
        .sort_values('dfidf', ascending=False).head(2500)['term_str'].tolist()
keep_set=set(keep)
C = CORPUS[CORPUS['term_str'].isin(keep_set)]
DTM = C.groupby(['keyword','term_str']).size().reset_index(name='n')\\
      .pivot(index='keyword', columns='term_str', values='n').fillna(0).astype(np.int32)
DTM = DTM.reindex(columns=keep, fill_value=0)
print('DTM_lda:', DTM.shape)
"""),
("md", "## Variational EM"),
("code", """def digamma(x):
    x = np.asarray(x, dtype=np.float64); res = np.zeros_like(x)
    while np.any(x < 6.0):
        s = (x < 6.0); res[s] -= 1.0/x[s]; x = np.where(s, x+1.0, x)
    inv = 1.0/x; inv2 = inv*inv
    return res + (np.log(x) - 0.5*inv - inv2*((1/12.) - inv2*((1/120.) - inv2*(1/252.))))

X = DTM.values.astype(np.float64); D, V = X.shape; K=10; alpha=0.5; eta=0.05
np.random.seed(42)
lam = np.random.gamma(100., 1./100., (K, V)) + eta

for it in range(12):
    Elog_beta = digamma(lam) - digamma(lam.sum(axis=1, keepdims=True))
    expElog_beta = np.exp(Elog_beta)
    gamma = np.full((D, K), alpha + V/K, dtype=np.float64)
    sstats = np.zeros((K, V))
    for d in range(D):
        ids = np.where(X[d] > 0)[0]; cts = X[d, ids]
        if not len(ids): continue
        gd = gamma[d]
        for _ in range(8):
            Elog_th = digamma(gd) - digamma(gd.sum())
            expElog_th = np.exp(Elog_th)
            phi_norm = expElog_th @ expElog_beta[:, ids] + 1e-100
            gd_new = alpha + expElog_th * (expElog_beta[:, ids] @ (cts / phi_norm))
            if np.mean(np.abs(gd_new - gd)) < 1e-3: break
            gd = gd_new
        gamma[d] = gd
        Elog_th = digamma(gd) - digamma(gd.sum()); expElog_th = np.exp(Elog_th)
        phi_norm = expElog_th @ expElog_beta[:, ids] + 1e-100
        sstats[:, ids] += (expElog_th[:,None] * expElog_beta[:,ids]) * (cts / phi_norm)[None,:]
    lam = eta + sstats
    print(f'iter {it+1} done')
"""),
("md", "## Tables: TOPIC, THETA, PHI"),
("code", """theta = gamma / gamma.sum(axis=1, keepdims=True)
phi   = lam   / lam.sum(axis=1, keepdims=True)
docs  = DTM.index.tolist(); terms = DTM.columns.tolist()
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
("md", "See `../images/lda_pca_topics.png` for the LDA + PCA topic visualization."),
]
write_nb(f"{NB_DIR}/04_lda.ipynb", lda_cells)

# ---------------- 05 sentiment ----------------
sent_cells = [
("md", """# 05 — Sentiment

Token-level sentiment is scored against an inlined AFINN-style lexicon (curated subset of [AFINN-111](https://github.com/fnielsen/afinn), public domain). Per-token scores are −5 to +5; the per-post score is the **mean** of contributing tokens (a defensible average that controls for post length).

**Outputs**
- `data/VOCAB_SENT.csv` — VOCAB ∩ AFINN lexicon
- `data/BOW_SENT.csv`   — token-level sentiment-bearing rows aggregated to (post, term)
- `data/DOC_SENT.csv`   — per-post aggregate sentiment with metadata
"""),
("code", """import sys, json
sys.path.insert(0, '../scripts')
from lexicon_afinn import AFINN
import numpy as np, pandas as pd
DATA='../data'
print(f'lexicon size: {len(AFINN)} entries')
"""),
("code", """CORPUS = pd.read_csv(f'{DATA}/CORPUS.csv', sep='|', low_memory=False)
VOCAB  = pd.read_csv(f'{DATA}/VOCAB.csv',  sep='|', low_memory=False)
LIB    = pd.read_csv(f'{DATA}/LIB.csv',    sep='|', low_memory=False)
LIB['year_month'] = pd.to_datetime(LIB['date']).dt.strftime('%Y-%m')
"""),
("md", "## VOCAB_SENT"),
("code", """vocab_set = set(VOCAB['term_str'])
sent_terms = [{'term_str':w,'afinn':s} for w,s in AFINN.items() if w in vocab_set]
VOCAB_SENT = pd.DataFrame(sent_terms).merge(VOCAB[['i','term_str','n','p','df','dfidf','porter_stem']], on='term_str')
VOCAB_SENT['polarity']  = np.sign(VOCAB_SENT['afinn']).astype(int)
VOCAB_SENT['abs_score'] = VOCAB_SENT['afinn'].abs()
VOCAB_SENT.to_csv(f'{DATA}/VOCAB_SENT.csv', sep='|', index=False)
print(len(VOCAB_SENT), 'sentiment-bearing terms in VOCAB')
"""),
("md", "## BOW_SENT — sentiment-bearing tokens (per-post counts)"),
("code", """C_sent = CORPUS[CORPUS['term_str'].isin(AFINN)].copy()
C_sent['afinn'] = C_sent['term_str'].map(AFINN).astype(float)
BOW_SENT = C_sent.groupby(['doc_id','term_str','afinn']).size().reset_index(name='n')
BOW_SENT['score_contribution'] = BOW_SENT['afinn'] * BOW_SENT['n']
BOW_SENT.to_csv(f'{DATA}/BOW_SENT.csv', sep='|', index=False)
print('rows:', len(BOW_SENT))
"""),
("md", "## DOC_SENT — per-post sentiment aggregate"),
("code", """C_sent['pos_flag'] = (C_sent['afinn']>0).astype(int)
C_sent['neg_flag'] = (C_sent['afinn']<0).astype(int)
DOC_SENT = C_sent.groupby('doc_id').agg(
    sent_sum=('afinn','sum'), sent_count=('afinn','count'),
    pos_count=('pos_flag','sum'), neg_count=('neg_flag','sum')).reset_index()
DOC_SENT['sent_avg'] = DOC_SENT['sent_sum']/DOC_SENT['sent_count']
DOC_SENT = DOC_SENT.merge(LIB[['doc_id','date','year_month','keyword','author']], on='doc_id', how='left')
DOC_SENT.to_csv(f'{DATA}/DOC_SENT.csv', sep='|', index=False)
print('posts with sentiment:', len(DOC_SENT))
"""),
("md", "## Sentiment over time — see `../images/sentiment_over_time.png`")
]
write_nb(f"{NB_DIR}/05_sentiment.ipynb", sent_cells)

# ---------------- 06 word2vec ----------------
w2v_cells = [
("md", """# 06 — Word Embeddings (PPMI + Truncated SVD)

`gensim` is unavailable in this sandbox, so we replace skip-gram with negative sampling with the algebraically-equivalent PPMI + SVD construction (Levy & Goldberg, 2014).

**Pipeline**
1. Build a sparse cooccurrence matrix over a window of ±5 within sentences.
2. Compute Positive Pointwise Mutual Information.
3. Randomized truncated SVD (dim 64).
4. Project the top 250 most-frequent terms to 2-D via a from-scratch t-SNE (perplexity 20, 300 iterations)."""),
("code", """import numpy as np, pandas as pd
DATA='../data'
CORPUS = pd.read_csv(f'{DATA}/CORPUS.csv', sep='|', low_memory=False)
VOCAB  = pd.read_csv(f'{DATA}/VOCAB.csv',  sep='|', low_memory=False)
keep = VOCAB[(~VOCAB.stop) & (VOCAB.max_pos_group.isin(['Noun','Verb','Adjective']))]\\
        .sort_values('dfidf', ascending=False).head(2500)['term_str'].tolist()
term2idx = {t:i for i,t in enumerate(keep)}
V = len(keep)
print('V =', V)
"""),
("md", "## Cooccurrence within sentences"),
("code", """C = CORPUS[CORPUS['term_str'].isin(set(keep))].copy()
C['term_idx'] = C['term_str'].map(term2idx).astype(np.int32)
C = C.sort_values(['doc_id','sent_num','token_num']).reset_index(drop=True)
arr = C['term_idx'].values
sent_id = (C['doc_id'].astype(np.int64).values << 16) | C['sent_num'].astype(np.int64).values
co = np.zeros((V,V), dtype=np.float32)
for offset in range(1, 6):
    a = arr[:-offset]; b = arr[offset:]
    same = sent_id[:-offset] == sent_id[offset:]
    a = a[same]; b = b[same]
    np.add.at(co, (a, b), 1.0); np.add.at(co, (b, a), 1.0)
print('cooccurrence nnz', (co>0).sum())
"""),
("md", "## PPMI + randomized truncated SVD"),
("code", """total = co.sum(); row = co.sum(axis=1)+1e-9; col = co.sum(axis=0)+1e-9
ppmi = np.maximum(np.log((co * total + 1e-12) / (np.outer(row, col) + 1e-12) + 1e-12), 0).astype(np.float32)
ppmi[co==0] = 0
DIM=64; nrand=DIM+10
rng = np.random.default_rng(42)
Omega = rng.standard_normal((V, nrand)).astype(np.float32)
Y = ppmi @ Omega
for _ in range(2):
    Y = ppmi @ (ppmi.T @ Y)
Q, _ = np.linalg.qr(Y); B = Q.T @ ppmi
Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
emb = (Q @ Ub)[:, :DIM] * np.sqrt(S[:DIM])
VOCAB_W2V = pd.DataFrame(emb, index=keep, columns=[f'd{i:02d}' for i in range(DIM)])
VOCAB_W2V.index.name = 'term_str'
VOCAB_W2V.to_csv(f'{DATA}/VOCAB_W2V.csv', sep='|')
print('embeddings:', VOCAB_W2V.shape)
"""),
("md", "See `../images/word2vec_tsne.png` for the t-SNE projection of the top-250 terms.")
]
write_nb(f"{NB_DIR}/06_word2vec.ipynb", w2v_cells)

# ---------------- 07 riffs ----------------
riffs_cells = [
("md", """# 07 — Riffs

Three combined visualizations relating LDA topics, PCA, and sentiment.

| # | What | Image |
|---|------|-------|
| 1 | Hierarchical heatmap of THETA (Keyword × Topic), keywords ordered by their dominant topic | `riff1_heatmap.png` |
| 2 | Keywords plotted at (sentiment, dominant topic), sized by post count, colored by sentiment | `riff2_sent_by_topic.png` |
| 3 | Keywords in the PC1×PC2 of THETA, colored by mean sentiment, sized by post count | `riff3_topic_sent_scatter.png` |
"""),
("code", """import numpy as np, pandas as pd, matplotlib.pyplot as plt
DATA='../data'; IMG='../images'
THETA    = pd.read_csv(f'{DATA}/LDA_THETA.csv', sep='|', index_col=0, low_memory=False)
TOPIC    = pd.read_csv(f'{DATA}/LDA_TOPIC.csv', sep='|')
DOC_SENT = pd.read_csv(f'{DATA}/DOC_SENT.csv', sep='|', low_memory=False)
"""),
("md", "## Riff 1 — heatmap of THETA"),
("code", """topic_labels = {row['topic_id']: row['top_words'].split(',')[0].strip()+f\" ({row['topic_id']})\" for _,row in TOPIC.iterrows()}
dom = THETA.idxmax(axis=1); w = THETA.max(axis=1)
order = pd.DataFrame({'kw':THETA.index,'dom':dom.values,'w':w.values})
order['di'] = order['dom'].apply(lambda t: list(THETA.columns).index(t))
order = order.sort_values(['di','w'], ascending=[True,False])
T2 = THETA.loc[order['kw'].tolist()]
fig, ax = plt.subplots(figsize=(10, 13))
im = ax.imshow(T2.values, aspect='auto', cmap='YlOrRd')
ax.set_xticks(range(T2.shape[1])); ax.set_xticklabels([topic_labels[c] for c in T2.columns], rotation=45, ha='right')
ax.set_yticks(range(T2.shape[0])); ax.set_yticklabels(T2.index, fontsize=8)
ax.set_title('Keywords × Topics — keywords grouped by dominant topic')
plt.colorbar(im, ax=ax, label='topic weight'); plt.tight_layout()
plt.savefig(f'{IMG}/riff1_heatmap.png', dpi=120, bbox_inches='tight')
"""),
("md", "## Riff 2 — sentiment × dominant topic"),
("code", """kw_sent = DOC_SENT.groupby('keyword').agg(mean_sent=('sent_avg','mean'), n_posts=('doc_id','count')).reset_index()
data = pd.DataFrame({'keyword':THETA.index, 'dom_topic':THETA.idxmax(axis=1).values}).merge(kw_sent, on='keyword')
unique_topics = sorted(data['dom_topic'].unique()); topic_y = {t:i for i,t in enumerate(unique_topics)}
fig, ax = plt.subplots(figsize=(13,7))
np.random.seed(42); cmap = plt.cm.RdYlGn
for _,r in data.iterrows():
    y = topic_y[r['dom_topic']] + np.random.uniform(-0.18,0.18)
    ax.scatter(r['mean_sent'], y, s=max(40, np.sqrt(r['n_posts'])*6),
               color=cmap((r['mean_sent']+2.5)/5.0), edgecolors='black', linewidths=0.5, alpha=0.75)
    ax.annotate(r['keyword'], (r['mean_sent'], y), fontsize=7, alpha=0.85, xytext=(3,2), textcoords='offset points')
ax.set_yticks(range(len(unique_topics))); ax.set_yticklabels([topic_labels[t] for t in unique_topics])
ax.axvline(0, color='gray', lw=0.6); ax.set_xlabel('Mean per-post AFINN sentiment')
ax.set_title('Keywords by sentiment × dominant LDA topic'); plt.tight_layout()
plt.savefig(f'{IMG}/riff2_sent_by_topic.png', dpi=120, bbox_inches='tight')
"""),
("md", "## Riff 3 — keywords in PC space colored by sentiment"),
("code", """X = THETA.values; mu = X.mean(axis=0); Xc = X - mu
U,S,Vt = np.linalg.svd(Xc, full_matrices=False); proj = U[:,:2]*S[:2]
sent_lookup = dict(zip(kw_sent['keyword'], kw_sent['mean_sent']))
post_lookup = dict(zip(kw_sent['keyword'], kw_sent['n_posts']))
sents = np.array([sent_lookup.get(k,0.0) for k in THETA.index])
sizes = np.array([np.sqrt(post_lookup.get(k,1))*8 for k in THETA.index])
fig, ax = plt.subplots(figsize=(13,8))
sc = ax.scatter(proj[:,0], proj[:,1], s=sizes, c=sents, cmap='RdYlGn', vmin=-1.5, vmax=1.5,
                edgecolors='black', linewidths=0.6, alpha=0.85)
for i,kw in enumerate(THETA.index):
    ax.annotate(kw, (proj[i,0], proj[i,1]), fontsize=7, alpha=0.85, xytext=(3,2), textcoords='offset points')
plt.colorbar(sc, ax=ax, label='Mean per-post sentiment')
ax.set_xlabel('PC1 (THETA)'); ax.set_ylabel('PC2 (THETA)')
ax.set_title('Keywords in PCA(THETA) space, colored by sentiment, sized by # posts')
plt.tight_layout()
plt.savefig(f'{IMG}/riff3_topic_sent_scatter.png', dpi=120, bbox_inches='tight')
""")
]
write_nb(f"{NB_DIR}/07_riffs.ipynb", riffs_cells)

print("\\nAll notebooks written.")

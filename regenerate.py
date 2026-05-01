"""
regenerate.py — One-shot script to regenerate all model tables and plots
using proper third-party libraries (NLTK, scikit-learn, gensim, afinn).

Run this ONCE on your local machine after:

    pip install nltk scikit-learn gensim afinn pandas numpy matplotlib

It will:
  1. Re-tag CORPUS.csv with NLTK's averaged-perceptron POS tagger (CORPUS.csv → CORPUS.csv).
  2. Refresh VOCAB.csv (NLTK PorterStemmer + nltk.corpus.stopwords).
  3. Refit LDA with sklearn.decomposition.LatentDirichletAllocation → LDA_TOPIC/THETA/PHI.csv.
  4. Refit Word2Vec with gensim.models.Word2Vec (skip-gram + negative sampling) → VOCAB_W2V.csv.
  5. Re-run sentiment with the official `afinn` package → VOCAB_SENT/BOW_SENT/DOC_SENT.csv.
  6. Regenerate all plots in images/ with refreshed inputs.

Usage:
    cd <repo>/                       # the repo root with data/, notebooks/, images/
    python regenerate.py             # all stages
    python regenerate.py --stage pos # only re-tag CORPUS
    python regenerate.py --stage lda --stage w2v   # only those stages

If you're missing CORPUS.csv (e.g. you only have CORPUS.csv.gz), gunzip it first:
    gunzip data/CORPUS.csv.gz
"""
import os, sys, argparse, time, json, re
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (auto-detected: assumes script lives at repo root)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
IMG  = os.path.join(ROOT, "images")
os.makedirs(DATA, exist_ok=True)
os.makedirs(IMG,  exist_ok=True)

STAGES = ["pos", "vocab", "tfidf", "pca", "lda", "w2v", "sentiment", "riffs", "summary"]


def stage_pos():
    """Re-POS-tag tokens with NLTK's averaged-perceptron tagger."""
    import nltk
    from nltk import pos_tag
    for pkg in ['punkt','punkt_tab','averaged_perceptron_tagger','averaged_perceptron_tagger_eng']:
        try: nltk.data.find(pkg)
        except LookupError: nltk.download(pkg, quiet=True)

    print("[pos] loading CORPUS.csv ...")
    t0 = time.time()
    CORPUS = pd.read_csv(f"{DATA}/CORPUS.csv", sep="|", low_memory=False)
    # Coerce token_str to string and drop any NaN/empty rows that would crash pos_tag.
    CORPUS["token_str"] = CORPUS["token_str"].astype(str)
    CORPUS["term_str"]  = CORPUS["term_str"].astype(str)
    CORPUS = CORPUS[(CORPUS["token_str"] != "nan") & (CORPUS["token_str"].str.len() > 0)].reset_index(drop=True)
    print(f"  loaded {len(CORPUS):,} rows in {time.time()-t0:.1f}s")

    POS_GROUP = {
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

    print("[pos] tagging by sentence (this may take a few minutes)...")
    t0 = time.time()
    # Build per-row pos tags. Any non-string token gets a default "NN".
    pos_per_idx = {}
    for (doc_id, sent_num), grp in CORPUS.groupby(['doc_id','sent_num'], sort=False):
        toks = [str(t) if pd.notna(t) else "" for t in grp['token_str'].tolist()]
        # Filter out empties and remember positions
        idx_list = grp.index.tolist()
        good = [(i, t) for i, t in zip(idx_list, toks) if t and t != "nan"]
        if not good:
            for i in idx_list: pos_per_idx[i] = "NN"
            continue
        good_idx, good_toks = zip(*good)
        try:
            tags = pos_tag(list(good_toks))
        except Exception:
            tags = [(t, "NN") for t in good_toks]
        for i, (_, tag) in zip(good_idx, tags):
            pos_per_idx[i] = tag
        # Fill in any tokens we filtered out
        for i in idx_list:
            if i not in pos_per_idx:
                pos_per_idx[i] = "NN"
    CORPUS["pos"] = CORPUS.index.map(pos_per_idx).fillna("NN")
    CORPUS["pos_group"] = CORPUS["pos"].map(POS_GROUP).fillna("Other")
    print(f"  tagged in {time.time()-t0:.1f}s")
    CORPUS.to_csv(f"{DATA}/CORPUS.csv", sep="|", index=False)
    print(f"[pos] wrote CORPUS.csv ({len(CORPUS):,} rows, NLTK POS tags)")


def stage_vocab():
    """Rebuild VOCAB with NLTK Porter stemmer and stopwords."""
    import nltk
    from nltk.stem import PorterStemmer
    from nltk.corpus import stopwords
    for pkg in ['stopwords']:
        try: nltk.data.find(f'corpora/{pkg}')
        except LookupError: nltk.download(pkg, quiet=True)

    print("[vocab] loading CORPUS ...")
    CORPUS = pd.read_csv(f"{DATA}/CORPUS.csv", sep="|", low_memory=False)
    n_docs = CORPUS['doc_id'].nunique()
    term_n = CORPUS['term_str'].value_counts()
    df_t   = CORPUS.groupby('term_str')['doc_id'].nunique()
    total = int(term_n.sum())
    terms = term_n.index.tolist()
    n_arr = term_n.values.astype(int)
    df_arr = df_t.reindex(terms).values.astype(int)
    p_arr = n_arr / total
    dfidf = (n_arr / total) * np.log(n_docs / np.maximum(1, df_arr))

    stemmer = PorterStemmer()
    SW = set(stopwords.words('english'))
    print(f"[vocab] stemming {len(terms):,} terms ...")
    stems = [stemmer.stem(t) for t in terms]

    pos_mode = (CORPUS.groupby(['term_str','pos']).size().reset_index(name='c')
                  .sort_values(['term_str','c'], ascending=[True,False])
                  .drop_duplicates('term_str').set_index('term_str')['pos'])
    posg_mode = (CORPUS.groupby(['term_str','pos_group']).size().reset_index(name='c')
                  .sort_values(['term_str','c'], ascending=[True,False])
                  .drop_duplicates('term_str').set_index('term_str')['pos_group'])

    VOCAB = pd.DataFrame({'term_str':terms,'n':n_arr,'p':p_arr,'df':df_arr,'dfidf':dfidf,
                          'porter_stem':stems,
                          'max_pos':[pos_mode.get(t,'NN') for t in terms],
                          'max_pos_group':[posg_mode.get(t,'Noun') for t in terms],
                          'stop':[t in SW for t in terms]})
    VOCAB = VOCAB.sort_values('n', ascending=False).reset_index(drop=True)
    VOCAB['i'] = np.arange(len(VOCAB))
    VOCAB = VOCAB[['i','term_str','n','p','df','dfidf','porter_stem','max_pos','max_pos_group','stop']]
    VOCAB.to_csv(f"{DATA}/VOCAB.csv", sep="|", index=False)
    print(f"[vocab] wrote VOCAB.csv ({len(VOCAB):,} terms)")


def stage_tfidf():
    """Recompute BOW (with tfidf), DTM, TFIDF, TFIDF_L2."""
    print("[tfidf] loading CORPUS, VOCAB ...")
    CORPUS = pd.read_csv(f"{DATA}/CORPUS.csv", sep="|", low_memory=False)
    VOCAB  = pd.read_csv(f"{DATA}/VOCAB.csv",  sep="|", low_memory=False)

    # BOW (per-keyword counts + tfidf)
    BOW = CORPUS.groupby(['keyword','term_str'], sort=False).size().reset_index(name='n')
    N_docs = BOW['keyword'].nunique()
    df_per_term = BOW.groupby('term_str')['keyword'].nunique()
    idf = np.log((1.0 + N_docs) / (1.0 + df_per_term)) + 1.0
    BOW['idf'] = BOW['term_str'].map(idf)
    BOW['tfidf'] = np.log1p(BOW['n']) * BOW['idf']
    BOW = BOW.drop(columns=['idf'])
    BOW.to_csv(f"{DATA}/BOW.csv", sep="|", index=False)
    print(f"[tfidf] BOW: {len(BOW):,}")

    # DTM
    DTM = (BOW.pivot_table(index='keyword', columns='term_str', values='n', fill_value=0)
              .astype('int32'))
    DTM.to_csv(f"{DATA}/DTM.csv", sep="|")
    print(f"[tfidf] DTM: {DTM.shape}")

    # TFIDF
    counts = DTM.values.astype(np.float64)
    tf  = np.log1p(counts)
    df_per_term = (counts > 0).sum(axis=0)
    idf_arr = np.log((1 + counts.shape[0]) / (1 + df_per_term)) + 1
    TFIDF = pd.DataFrame(tf * idf_arr, index=DTM.index, columns=DTM.columns)
    TFIDF.to_csv(f"{DATA}/TFIDF.csv", sep="|")
    print(f"[tfidf] TFIDF: {TFIDF.shape}")

    # TFIDF_L2 reduced + normalized
    K = 4000
    sig = (VOCAB[~VOCAB['stop']].sort_values('dfidf', ascending=False).head(K)['term_str'].tolist())
    sig = [t for t in sig if t in TFIDF.columns]
    T2 = TFIDF[sig].copy()
    norms = np.sqrt((T2.values**2).sum(axis=1, keepdims=True)); norms[norms==0]=1
    TFIDF_L2 = pd.DataFrame(T2.values/norms, index=T2.index, columns=T2.columns)
    TFIDF_L2.to_csv(f"{DATA}/TFIDF_L2.csv", sep="|")
    print(f"[tfidf] TFIDF_L2: {TFIDF_L2.shape}")


def stage_pca():
    """PCA via numpy SVD on TFIDF_L2 + 4 scatter plots."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("[pca] loading TFIDF_L2 ...")
    T = pd.read_csv(f"{DATA}/TFIDF_L2.csv", sep="|", index_col=0, low_memory=False)
    X = T.values; mu = X.mean(axis=0); Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    expl = (S**2)/(S**2).sum()
    K = 10
    DCM  = pd.DataFrame(U[:,:K]*S[:K], index=T.index, columns=[f'PC{i+1}' for i in range(K)])
    LOAD = pd.DataFrame(Vt[:K,:],       index=[f'PC{i+1}' for i in range(K)], columns=T.columns)
    COMP = pd.DataFrame({'component':[f'PC{i+1}' for i in range(K)],
                         'singular_value':S[:K], 'eigenvalue':S[:K]**2,
                         'explained_var_ratio':expl[:K], 'cumulative_var':np.cumsum(expl[:K])})
    DCM.to_csv(f"{DATA}/PCA_DCM.csv", sep="|")
    LOAD.to_csv(f"{DATA}/PCA_LOADINGS.csv", sep="|")
    COMP.to_csv(f"{DATA}/PCA_COMPONENTS.csv", sep="|", index=False)
    print(f"[pca] DCM:{DCM.shape}  LOAD:{LOAD.shape}  COMP:{COMP.shape}")

    # Scatter plots (PC1×PC2 docs+loadings; PC3×PC4 docs+loadings)
    KW_GROUPS = {
        "DonaldTrump":"Pro-Trump","FJB":"Anti-Biden","FakeNews":"Anti-Media","Father":"Family",
        "J6":"Election Conspiracy","JoeBiden":"Anti-Biden","Juneteenth":"Other","MAGA":"Pro-Trump",
        "Putin":"Russia/Ukraine","SaveAmerica":"Pro-Trump","TrumpVance2024":"Pro-Trump","Truth":"Conspiracy",
        "dad":"Family","detroit":"Other","diedsuddenly":"Conspiracy","texas":"Other","AmericaFirst":"Pro-Trump",
        "CIA":"Conspiracy","FreeAssange":"Conspiracy","HunterBiden":"Anti-Biden","PresidentialDebate2024":"Election",
        "Treason":"Election Conspiracy","TrumpWon":"Election Conspiracy","WWG1WGA":"QAnon",
        "russia":"Russia/Ukraine","savethechildren":"QAnon","trumpflynn2024":"Pro-Trump",
        "tuckercarlson":"Anti-Media","God":"Religion","illegalimmigration":"Immigration","draft":"Other",
        "America":"Patriotism","fathersday":"Family","CNN":"Anti-Media","deepstate":"Conspiracy",
        "usa":"Patriotism","DJT":"Pro-Trump","VoteForTrumpNoTaxOnTips":"Pro-Trump","Jesus":"Religion",
        "FlagDay2024":"Patriotism","paulryan":"Anti-Establishment","HappyBirthdayTrump":"Pro-Trump",
        "Obama":"Anti-Establishment","flagday":"Patriotism","HappyFathersDay":"Family","birdflu":"Conspiracy",
        "Virginia":"Other","PEOPLES2024":"Other","debatenight":"Election","JakeTapper":"Anti-Media",
        "Freespeech":"Other","EndTheFed":"Conspiracy","JamaalBowman":"Other","Prayer":"Religion",
        "BigMike":"Conspiracy","Istandwithstevebannon":"Pro-Trump","ncswic":"QAnon","JillBiden":"Anti-Biden",
        "NancyPelosi":"Anti-Establishment","LIAR":"Other","bible":"Religion","CrimesAgainstHumanity":"Conspiracy",
        "FAFO":"Other","cheapfake":"Anti-Media","Disney":"Other","WETHEPEOPLE":"Patriotism",
        "climatehoax":"Conspiracy","stevebannon":"Pro-Trump","YourNews":"Other",
        "TooBigToRig":"Election Conspiracy","searchresult":"Other"}
    groups = pd.Series([KW_GROUPS.get(k,"Other") for k in DCM.index], index=DCM.index)
    unique_groups = sorted(groups.unique()); cmap = plt.cm.tab20
    group_color = {g: cmap(i % 20) for i,g in enumerate(unique_groups)}

    def doc_scatter(pcA, pcB, fname, title):
        plt.figure(figsize=(11,7))
        for g in unique_groups:
            mask = groups == g
            plt.scatter(DCM.loc[mask, pcA], DCM.loc[mask, pcB],
                        s=80, color=group_color[g], label=g, edgecolors="black", linewidths=0.6, alpha=0.85)
        for kw in DCM.index:
            plt.annotate(kw, (DCM.loc[kw, pcA], DCM.loc[kw, pcB]),
                         fontsize=7, alpha=0.7, xytext=(3,2), textcoords="offset points")
        plt.axhline(0, color="gray", lw=0.5); plt.axvline(0, color="gray", lw=0.5)
        plt.xlabel(f"{pcA} ({expl[int(pcA[2:])-1]*100:.1f}%)")
        plt.ylabel(f"{pcB} ({expl[int(pcB[2:])-1]*100:.1f}%)")
        plt.title(title); plt.legend(bbox_to_anchor=(1.02,1), loc="upper left", fontsize=8, frameon=True)
        plt.tight_layout(); plt.savefig(f"{IMG}/{fname}", dpi=120, bbox_inches="tight"); plt.close()

    def loadings_scatter(pcA, pcB, fname, title):
        pi = int(pcA[2:])-1; pj = int(pcB[2:])-1
        a = LOAD.iloc[pi].values; b = LOAD.iloc[pj].values
        score = np.sqrt(a**2 + b**2); keep = np.argsort(score)[-100:]
        plt.figure(figsize=(11,7))
        plt.scatter(a[keep], b[keep], s=22, alpha=0.55, color="steelblue")
        for k in keep[-50:]:
            plt.annotate(LOAD.columns[k], (a[k], b[k]), fontsize=8, alpha=0.85)
        plt.axhline(0, color="gray", lw=0.5); plt.axvline(0, color="gray", lw=0.5)
        plt.xlabel(f"{pcA} loading"); plt.ylabel(f"{pcB} loading"); plt.title(title)
        plt.tight_layout(); plt.savefig(f"{IMG}/{fname}", dpi=120, bbox_inches="tight"); plt.close()

    doc_scatter("PC1","PC2","pca_docs_pc1_pc2.png","Keywords in PC1 × PC2 (colored by theme)")
    loadings_scatter("PC1","PC2","pca_loadings_pc1_pc2.png","Top loadings in PC1 × PC2")
    doc_scatter("PC3","PC4","pca_docs_pc3_pc4.png","Keywords in PC3 × PC4 (colored by theme)")
    loadings_scatter("PC3","PC4","pca_loadings_pc3_pc4.png","Top loadings in PC3 × PC4")
    print("[pca] saved 4 scatter plots")


def stage_lda():
    """Refit LDA with sklearn."""
    from sklearn.decomposition import LatentDirichletAllocation
    print("[lda] loading CORPUS, VOCAB ...")
    CORPUS = pd.read_csv(f"{DATA}/CORPUS.csv", sep="|", low_memory=False)
    VOCAB  = pd.read_csv(f"{DATA}/VOCAB.csv",  sep="|", low_memory=False)
    keep = (VOCAB[(~VOCAB['stop']) & (VOCAB['max_pos_group'].isin(['Noun','Verb']))]
              .sort_values('dfidf', ascending=False).head(2500)['term_str'].tolist())
    keep_set = set(keep)
    C = CORPUS[CORPUS['term_str'].isin(keep_set)]
    DTM = (C.groupby(['keyword','term_str']).size()
            .reset_index(name='n')
            .pivot(index='keyword', columns='term_str', values='n')
            .fillna(0).astype(np.int32))
    DTM = DTM.reindex(columns=keep, fill_value=0)
    print(f"[lda] DTM: {DTM.shape}, fitting sklearn LDA ...")
    K = 10
    model = LatentDirichletAllocation(
        n_components=K, doc_topic_prior=0.5, topic_word_prior=0.05,
        learning_method='batch', max_iter=30, random_state=42, n_jobs=-1, verbose=0)
    theta = model.fit_transform(DTM.values)
    phi   = model.components_
    phi   = phi / phi.sum(axis=1, keepdims=True)

    terms = DTM.columns.tolist(); docs = DTM.index.tolist()
    top_words = [[terms[i] for i in np.argsort(phi[k])[::-1][:12]] for k in range(K)]
    TOPIC = pd.DataFrame({'topic_id':[f'T{k:02d}' for k in range(K)],
                          'mean_weight': theta.mean(axis=0),
                          'top_words':[', '.join(t) for t in top_words]}).sort_values('mean_weight', ascending=False)
    THETA = pd.DataFrame(theta, index=docs, columns=[f'T{k:02d}' for k in range(K)])
    PHI   = pd.DataFrame(phi,   index=[f'T{k:02d}' for k in range(K)], columns=terms)
    THETA.to_csv(f"{DATA}/LDA_THETA.csv", sep="|")
    PHI.to_csv(  f"{DATA}/LDA_PHI.csv",   sep="|")
    TOPIC.to_csv(f"{DATA}/LDA_TOPIC.csv", sep="|", index=False)
    print(f"[lda] topics:")
    print(TOPIC.to_string(index=False))

    # LDA + PCA visualization: project topics into PCA(THETA) space, sized by mean weight
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Xt = THETA.values.T
    Xtc = Xt - Xt.mean(axis=0)
    Ut, St, _ = np.linalg.svd(Xtc, full_matrices=False)
    topic_2d = Ut[:, :2] * St[:2]
    topics = THETA.columns.tolist()
    mean_w = THETA.mean(axis=0).values

    KW_GROUPS = {  # (same coarse labels used elsewhere)
        "DonaldTrump":"Pro-Trump","FJB":"Anti-Biden","FakeNews":"Anti-Media","Father":"Family",
        "MAGA":"Pro-Trump","God":"Religion","Jesus":"Religion","WWG1WGA":"QAnon",
        "savethechildren":"QAnon","HunterBiden":"Anti-Biden","Treason":"Election Conspiracy",
        "TrumpWon":"Election Conspiracy","fathersday":"Family","flagday":"Patriotism",
        "FlagDay2024":"Patriotism","SaveAmerica":"Pro-Trump","TrumpVance2024":"Pro-Trump",
        "AmericaFirst":"Pro-Trump","russia":"Russia/Ukraine","Putin":"Russia/Ukraine",
        "deepstate":"Conspiracy","Truth":"Conspiracy","CIA":"Conspiracy"
    }
    dom_group = []
    for ti, t in enumerate(topics):
        weights = THETA[t].values
        grp_sum = {}
        for kw, w in zip(THETA.index, weights):
            g = KW_GROUPS.get(kw, "Other")
            grp_sum[g] = grp_sum.get(g, 0) + w
        dom_group.append(max(grp_sum, key=grp_sum.get))

    unique_groups = sorted(set(dom_group + list(KW_GROUPS.values())))
    cmap = plt.cm.tab20
    group_color = {g: cmap(i % 20) for i, g in enumerate(unique_groups)}
    sizes = (mean_w / mean_w.max()) * 2200 + 300
    TOPIC_LABELS = TOPIC.set_index("topic_id")["top_words"].apply(lambda s: ", ".join(s.split(", ")[:3]))

    plt.figure(figsize=(11, 7))
    seen = set(); leg = []
    for ti, t in enumerate(topics):
        plt.scatter(topic_2d[ti, 0], topic_2d[ti, 1], s=sizes[ti],
                    color=group_color[dom_group[ti]], edgecolors="black",
                    linewidths=1.0, alpha=0.85)
        plt.annotate(f"{t}\n{TOPIC_LABELS[t][:30]}",
                     (topic_2d[ti, 0], topic_2d[ti, 1]),
                     ha="center", va="center", fontsize=8, fontweight="bold")
        if dom_group[ti] not in seen:
            seen.add(dom_group[ti])
            leg.append(plt.scatter([], [], color=group_color[dom_group[ti]],
                                    s=120, edgecolors="black", linewidths=0.6,
                                    label=dom_group[ti]))
    plt.axhline(0, color="gray", lw=0.5); plt.axvline(0, color="gray", lw=0.5)
    plt.xlabel("PC1 (of THETA)"); plt.ylabel("PC2 (of THETA)")
    plt.title("LDA topics in PCA space of THETA (size = mean doc weight)")
    plt.legend(handles=leg, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{IMG}/lda_pca_topics.png", dpi=120, bbox_inches="tight"); plt.close()
    print("[lda] saved lda_pca_topics.png")


def stage_w2v():
    """Train gensim Word2Vec embeddings and produce t-SNE plot."""
    from gensim.models import Word2Vec
    from sklearn.manifold import TSNE
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    print("[w2v] loading CORPUS, VOCAB ...")
    CORPUS = pd.read_csv(f"{DATA}/CORPUS.csv", sep="|", low_memory=False)
    VOCAB  = pd.read_csv(f"{DATA}/VOCAB.csv",  sep="|", low_memory=False)

    sentences = (CORPUS.groupby(['doc_id','sent_num'])['term_str'].apply(list).tolist())
    print(f"[w2v] training on {len(sentences):,} sentences ...")
    model = Word2Vec(sentences=sentences, vector_size=64, window=5, min_count=5,
                     sg=1, negative=5, epochs=10, workers=4, seed=42)
    print(f"[w2v] vocab: {len(model.wv.key_to_index)}")

    terms = list(model.wv.key_to_index.keys())
    emb = np.vstack([model.wv[t] for t in terms])
    pd.DataFrame(emb, index=terms, columns=[f'd{i:02d}' for i in range(emb.shape[1])])\
      .rename_axis('term_str').to_csv(f"{DATA}/VOCAB_W2V.csv", sep="|")

    fmap = dict(zip(VOCAB['term_str'], VOCAB['n']))
    top = sorted([t for t in terms if t in fmap], key=lambda t: -fmap[t])[:250]
    top_emb = np.vstack([model.wv[t] for t in top])
    print("[w2v] running sklearn t-SNE ...")
    # sklearn >=1.5 renamed n_iter -> max_iter
    try:
        tsne = TSNE(n_components=2, perplexity=20, max_iter=1000, random_state=42, init='pca')
    except TypeError:
        tsne = TSNE(n_components=2, perplexity=20, n_iter=1000, random_state=42, init='pca')
    Y = tsne.fit_transform(top_emb)

    plt.figure(figsize=(13,9))
    plt.scatter(Y[:,0], Y[:,1], s=18, alpha=0.55, color='darkblue')
    for i, t in enumerate(top):
        plt.annotate(t, (Y[i,0], Y[i,1]), fontsize=8, alpha=0.85)
    plt.title(f'gensim Word2Vec embeddings projected by t-SNE (top {len(top)} terms)')
    plt.xlabel('t-SNE 1'); plt.ylabel('t-SNE 2'); plt.tight_layout()
    plt.savefig(f"{IMG}/word2vec_tsne.png", dpi=120, bbox_inches="tight"); plt.close()
    print("[w2v] saved word2vec_tsne.png")


def stage_sentiment():
    """Re-score sentiment using the official `afinn` package, falling back to inlined lexicon."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    CORPUS = pd.read_csv(f"{DATA}/CORPUS.csv", sep="|", low_memory=False)
    VOCAB  = pd.read_csv(f"{DATA}/VOCAB.csv",  sep="|", low_memory=False)

    AFINN_DICT = {}
    SOURCE = ""
    try:
        from afinn import Afinn
        afinn = Afinn(language='en')
        # Score every term in our vocab via the public API. This sidesteps
        # any private-attribute differences across afinn versions.
        for term in set(VOCAB['term_str'].dropna().astype(str)):
            s = afinn.score(term)
            if s != 0:
                AFINN_DICT[term] = int(s)
        SOURCE = 'afinn package (AFINN-165, public API)'
    except Exception as e:
        print(f"[sentiment] afinn package unavailable ({e}); falling back to inlined lexicon")
        sys.path.insert(0, os.path.join(ROOT, 'scripts'))
        from lexicon_afinn import AFINN as AFINN_DICT
        SOURCE = 'inlined AFINN-style lexicon (scripts/lexicon_afinn.py, ~1800 entries)'
    print(f"[sentiment] using {SOURCE}; {len(AFINN_DICT)} entries")
    LIB    = pd.read_csv(f"{DATA}/LIB.csv",    sep="|", low_memory=False)
    LIB['year_month'] = pd.to_datetime(LIB['date'], errors='coerce').dt.strftime('%Y-%m')

    # VOCAB_SENT
    VS = (pd.DataFrame({'term_str':list(AFINN_DICT.keys()), 'afinn':list(AFINN_DICT.values())})
            .merge(VOCAB[['i','term_str','n','p','df','dfidf','porter_stem']], on='term_str'))
    VS['polarity']  = np.sign(VS['afinn']).astype(int)
    VS['abs_score'] = VS['afinn'].abs()
    VS.to_csv(f"{DATA}/VOCAB_SENT.csv", sep="|", index=False)
    print(f"[sentiment] VOCAB_SENT: {len(VS)}")

    # BOW_SENT
    C = CORPUS[CORPUS['term_str'].isin(AFINN_DICT)].copy()
    C['afinn'] = C['term_str'].map(AFINN_DICT).astype(float)
    C['pos_flag'] = (C['afinn'] > 0).astype(np.int32)
    C['neg_flag'] = (C['afinn'] < 0).astype(np.int32)
    BOW_SENT = C.groupby(['doc_id','term_str','afinn']).size().reset_index(name='n')
    BOW_SENT['score_contribution'] = BOW_SENT['afinn'] * BOW_SENT['n']
    BOW_SENT.to_csv(f"{DATA}/BOW_SENT.csv", sep="|", index=False)
    print(f"[sentiment] BOW_SENT: {len(BOW_SENT):,}")

    # DOC_SENT
    DOC_SENT = C.groupby('doc_id').agg(sent_sum=('afinn','sum'),
                                        sent_count=('afinn','count'),
                                        pos_count=('pos_flag','sum'),
                                        neg_count=('neg_flag','sum')).reset_index()
    DOC_SENT['sent_avg'] = DOC_SENT['sent_sum']/DOC_SENT['sent_count']
    DOC_SENT = DOC_SENT.merge(LIB[['doc_id','date','year_month','keyword','author']], on='doc_id', how='left')
    DOC_SENT.to_csv(f"{DATA}/DOC_SENT.csv", sep="|", index=False)
    print(f"[sentiment] DOC_SENT: {len(DOC_SENT):,}")

    # plot
    ym = (DOC_SENT.groupby('year_month').agg(mean_sent=('sent_avg','mean'),
                                              n_posts=('doc_id','count'))
                  .reset_index().sort_values('year_month'))
    fig, ax1 = plt.subplots(figsize=(13,5))
    ax1.bar(ym['year_month'], ym['mean_sent'],
            color=np.where(ym['mean_sent']>=0,'#3a7d44','#b32d2d'), alpha=0.85)
    ax1.axhline(0, color='black', lw=0.7)
    ax1.set_ylabel('Mean per-post AFINN sentiment'); ax1.set_xlabel('Year-month')
    ax1.set_title(f'Sentiment over time — {SOURCE}'); plt.xticks(rotation=45, ha='right')
    ax2 = ax1.twinx()
    ax2.plot(ym['year_month'], ym['n_posts'], color='navy', marker='o', lw=1.5)
    ax2.set_ylabel('# posts (with sentiment)', color='navy')
    plt.tight_layout()
    plt.savefig(f"{IMG}/sentiment_over_time.png", dpi=120, bbox_inches='tight'); plt.close()
    print("[sentiment] saved sentiment_over_time.png")


def stage_riffs():
    """Re-render the 3 riffs and PCA/LDA visualizations."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    THETA    = pd.read_csv(f"{DATA}/LDA_THETA.csv", sep="|", index_col=0)
    TOPIC    = pd.read_csv(f"{DATA}/LDA_TOPIC.csv", sep="|")
    DOC_SENT = pd.read_csv(f"{DATA}/DOC_SENT.csv", sep="|", low_memory=False)
    DCM      = pd.read_csv(f"{DATA}/PCA_DCM.csv", sep="|", index_col=0)
    LOAD     = pd.read_csv(f"{DATA}/PCA_LOADINGS.csv", sep="|", index_col=0)

    topic_labels = {row['topic_id']: row['top_words'].split(',')[0].strip()+f" ({row['topic_id']})"
                    for _,row in TOPIC.iterrows()}

    # Riff 1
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
    plt.savefig(f"{IMG}/riff1_heatmap.png", dpi=120, bbox_inches='tight'); plt.close()

    # Riff 2 & 3
    kw_sent = DOC_SENT.groupby('keyword').agg(mean_sent=('sent_avg','mean'),
                                              n_posts=('doc_id','count')).reset_index()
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
    plt.savefig(f"{IMG}/riff2_sent_by_topic.png", dpi=120, bbox_inches='tight'); plt.close()

    X = THETA.values; mu = X.mean(axis=0); Xc = X - mu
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
    plt.savefig(f"{IMG}/riff3_topic_sent_scatter.png", dpi=120, bbox_inches='tight'); plt.close()
    print("[riffs] saved riff1/2/3 plots")


def stage_summary():
    """Write a small JSON summary dumping the key counts."""
    LIB    = pd.read_csv(f"{DATA}/LIB.csv",    sep="|", low_memory=False)
    CORPUS = pd.read_csv(f"{DATA}/CORPUS.csv", sep="|", low_memory=False)
    VOCAB  = pd.read_csv(f"{DATA}/VOCAB.csv",  sep="|", low_memory=False)
    summary = dict(
        n_posts=int(len(LIB)),
        n_tokens=int(len(CORPUS)),
        n_terms=int(len(VOCAB)),
        n_authors=int(LIB['author'].nunique()),
        n_keywords=int(LIB['keyword'].nunique()),
        avg_post_chars=float(LIB['char_len'].mean()),
        date_min=str(LIB['date'].min()), date_max=str(LIB['date'].max()),
        top20_dfidf_terms=VOCAB[~VOCAB['stop']].sort_values('dfidf', ascending=False).head(20)['term_str'].tolist(),
    )
    json.dump(summary, open(f"{DATA}/_ingest_summary.json","w"), indent=2)
    print("[summary]", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="append", choices=STAGES,
                        help="stage(s) to run (default: all)")
    args = parser.parse_args()
    stages = args.stage if args.stage else STAGES

    for s in stages:
        print(f"\n========== stage: {s} ==========")
        globals()[f"stage_{s}"]()

    print("\nAll done.")
    print("If you compressed CORPUS.csv, regzip it before pushing:  gzip data/CORPUS.csv")


if __name__ == "__main__":
    main()

"""
01_ingest.py — Build LIB, CORPUS, VOCAB tables from raw TruthSocial CSV.

OHCO: Keyword > Author > Post > Sentence > Token

Outputs (data/):
  - LIB.csv     (one row per post; |-delimited)
  - CORPUS.csv  (one row per token; |-delimited; >= 500K rows)
  - VOCAB.csv   (one row per term;  |-delimited)
"""
import re
import os
import sys
import math
import random
import pandas as pd
import numpy as np
from collections import Counter, defaultdict

random.seed(42); np.random.seed(42)

# ---------- paths ----------
RAW_CSV = "/sessions/sleepy-hopeful-ramanujan/mnt/TS/TruthSocial_2024_ElectionDataset.csv"
DATA = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"
os.makedirs(DATA, exist_ok=True)

# ---------- 1. Load + stratified sample ----------
print("[1/6] Loading CSV (chunked)...")
USECOLS = ["external_id","timestamp","author_username","status","Keyword",
           "like_count","reply_count","retruth_count","is_quote","is_retruth","is_reply"]
chunks = []
for ck in pd.read_csv(RAW_CSV, usecols=USECOLS, low_memory=False, chunksize=200_000):
    ck = ck[ck["status"].notna() & (ck["status"].str.strip().str.len() > 5)]
    chunks.append(ck)
df = pd.concat(chunks, ignore_index=True)
print(f"   total usable posts: {len(df):,}")

# stratified sample by Keyword to get ~15K posts
TARGET_N = 15000
n_kw = df["Keyword"].nunique()
per_kw = max(50, TARGET_N // max(1, n_kw))
sampled = df.groupby("Keyword", group_keys=False).apply(
    lambda g: g.sample(min(len(g), per_kw), random_state=42)
).reset_index(drop=True)
sampled = sampled.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"   sampled {len(sampled):,} posts across {n_kw} keywords (~{per_kw}/kw)")

# ---------- 2. LIB table ----------
print("[2/6] Building LIB table...")
LIB = sampled.copy()
LIB["doc_id"] = np.arange(len(LIB))
LIB["timestamp"] = pd.to_datetime(LIB["timestamp"], errors="coerce")
LIB["date"] = LIB["timestamp"].dt.date.astype(str)
LIB["year_month"] = LIB["timestamp"].dt.strftime("%Y-%m")
LIB["text"] = LIB["status"].astype(str)
LIB["char_len"] = LIB["text"].str.len()
LIB["word_len"] = LIB["text"].str.split().str.len()

LIB_OUT = LIB[[
    "doc_id","external_id","author_username","Keyword","timestamp","date","year_month",
    "like_count","reply_count","retruth_count","is_quote","is_retruth","is_reply",
    "char_len","word_len","text"
]].rename(columns={"author_username":"author","Keyword":"keyword","external_id":"post_id"})
LIB_OUT.to_csv(f"{DATA}/LIB.csv", sep="|", index=False)
print(f"   wrote LIB.csv  rows={len(LIB_OUT):,}  avg_chars={LIB_OUT.char_len.mean():.1f}")

# ---------- 3. Tokenize + sentence split ----------
print("[3/6] Tokenizing (sentence + word)...")
HASH_RE   = re.compile(r"#(\w+)")
URL_RE    = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE= re.compile(r"@(\w+)")
HTML_RE   = re.compile(r"<[^>]+>")
SENT_SPLIT_RE = re.compile(r"(?<=[\.!\?])\s+|\n+")
WORD_RE   = re.compile(r"[A-Za-z][A-Za-z\-']{1,}")  # alpha tokens 2+ chars

def clean_text(s: str) -> str:
    s = HTML_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    return s

records = []  # one per token
n_kept = 0
for kw, author, doc_id, txt in zip(LIB_OUT["keyword"], LIB_OUT["author"], LIB_OUT["doc_id"], LIB_OUT["text"]):
    cleaned = clean_text(str(txt))
    sents = [s.strip() for s in SENT_SPLIT_RE.split(cleaned) if s.strip()]
    for s_idx, s in enumerate(sents):
        toks = WORD_RE.findall(s)
        for t_idx, tok in enumerate(toks):
            records.append((kw, author, doc_id, s_idx, t_idx, tok))
            n_kept += 1
print(f"   produced {n_kept:,} token rows")

# ---------- 4. Term normalization, POS, Porter stem ----------
print("[4/6] Normalizing terms / POS-tagging / stemming...")

# A small but effective rule-based POS tagger.
PRON = {"i":"PRP","me":"PRP","my":"PRP$","mine":"PRP","you":"PRP","your":"PRP$","yours":"PRP",
        "he":"PRP","him":"PRP","his":"PRP$","she":"PRP","her":"PRP","hers":"PRP",
        "it":"PRP","its":"PRP$","we":"PRP","us":"PRP","our":"PRP$","ours":"PRP",
        "they":"PRP","them":"PRP","their":"PRP$","theirs":"PRP",
        "this":"DT","that":"DT","these":"DT","those":"DT","a":"DT","an":"DT","the":"DT",
        "some":"DT","any":"DT","all":"DT","no":"DT","every":"DT"}
PREP = {"in":"IN","on":"IN","at":"IN","by":"IN","for":"IN","with":"IN","about":"IN","against":"IN",
        "between":"IN","into":"IN","through":"IN","during":"IN","before":"IN","after":"IN",
        "above":"IN","below":"IN","from":"IN","up":"IN","down":"IN","over":"IN","under":"IN",
        "of":"IN","to":"TO","as":"IN","than":"IN","because":"IN","if":"IN","while":"IN"}
CONJ = {"and":"CC","or":"CC","but":"CC","nor":"CC","so":"CC","yet":"CC","for":"CC"}
MODAL= {"can":"MD","could":"MD","will":"MD","would":"MD","shall":"MD","should":"MD",
        "may":"MD","might":"MD","must":"MD"}
BE   = {"be":"VB","is":"VBZ","am":"VBP","are":"VBP","was":"VBD","were":"VBD","been":"VBN","being":"VBG"}
HAVE = {"have":"VBP","has":"VBZ","had":"VBD","having":"VBG"}
DO   = {"do":"VBP","does":"VBZ","did":"VBD","doing":"VBG","done":"VBN"}
WH   = {"who":"WP","whom":"WP","whose":"WP$","what":"WP","which":"WDT","when":"WRB","where":"WRB",
        "why":"WRB","how":"WRB"}
NEG  = {"not":"RB","n't":"RB","never":"RB"}
SPECIAL = {**PRON, **PREP, **CONJ, **MODAL, **BE, **HAVE, **DO, **WH, **NEG}

def rule_pos(term: str) -> str:
    t = term.lower()
    if t in SPECIAL: return SPECIAL[t]
    if t.endswith("'s"): return "POS"
    # adverbs
    if t.endswith("ly") and len(t) > 4: return "RB"
    # verb forms
    if t.endswith("ing") and len(t) > 4: return "VBG"
    if t.endswith("ed") and len(t) > 3:  return "VBD"
    # comparative / superlative
    if t.endswith("est") and len(t) > 4: return "JJS"
    if t.endswith("er") and len(t) > 3:  return "JJR"
    # adjectives
    if t.endswith(("ous","ful","less","ive","able","ible","al","ic","ish")) and len(t) > 5:
        return "JJ"
    # plural noun
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3: return "NNS"
    # default to noun
    return "NN"

POS_GROUP = {
    "NN":"Noun","NNS":"Noun","NNP":"Noun","NNPS":"Noun",
    "VB":"Verb","VBD":"Verb","VBG":"Verb","VBN":"Verb","VBP":"Verb","VBZ":"Verb","MD":"Verb",
    "JJ":"Adjective","JJR":"Adjective","JJS":"Adjective",
    "RB":"Adverb","RBR":"Adverb","RBS":"Adverb",
    "PRP":"Pronoun","PRP$":"Pronoun","WP":"Pronoun","WP$":"Pronoun",
    "DT":"Determiner","WDT":"Determiner",
    "IN":"Preposition","TO":"Preposition","CC":"Conjunction",
    "WRB":"Adverb","POS":"Punct","UH":"Other"
}

# Porter stemmer (compact) -- adapted to be self-contained
class PorterStemmer:
    """Vanilla Porter (1980). Pure-python implementation."""
    def __init__(self):
        self.b = ""; self.k = 0; self.k0 = 0; self.j = 0
    def cons(self, i):
        ch = self.b[i]
        if ch in "aeiou": return False
        if ch == 'y': return True if i == self.k0 else (not self.cons(i-1))
        return True
    def m(self):
        n=0; i=self.k0
        while True:
            if i > self.j: return n
            if not self.cons(i): break
            i+=1
        i+=1
        while True:
            while True:
                if i > self.j: return n
                if self.cons(i): break
                i+=1
            i+=1; n+=1
            while True:
                if i > self.j: return n
                if not self.cons(i): break
                i+=1
            i+=1
    def vowelinstem(self):
        for i in range(self.k0, self.j+1):
            if not self.cons(i): return True
        return False
    def doublec(self, j):
        if j < self.k0+1: return False
        if self.b[j] != self.b[j-1]: return False
        return self.cons(j)
    def cvc(self, i):
        if i < self.k0+2 or not self.cons(i) or self.cons(i-1) or not self.cons(i-2): return False
        ch = self.b[i]
        if ch in "wxy": return False
        return True
    def ends(self, s):
        L = len(s)
        if s[L-1] != self.b[self.k]: return False
        if L > self.k - self.k0 + 1: return False
        if self.b[self.k-L+1:self.k+1] != s: return False
        self.j = self.k - L
        return True
    def setto(self, s):
        self.b = self.b[:self.j+1] + s + self.b[self.j+len(s)+1:]
        self.k = self.j + len(s)
    def r(self, s):
        if self.m() > 0: self.setto(s)
    def step1ab(self):
        if self.b[self.k] == 's':
            if self.ends("sses"): self.k -= 2
            elif self.ends("ies"): self.setto("i")
            elif self.b[self.k-1] != 's': self.k -= 1
        if self.ends("eed"):
            if self.m() > 0: self.k -= 1
        elif (self.ends("ed") or self.ends("ing")) and self.vowelinstem():
            self.k = self.j
            if self.ends("at"): self.setto("ate")
            elif self.ends("bl"): self.setto("ble")
            elif self.ends("iz"): self.setto("ize")
            elif self.doublec(self.k):
                self.k -= 1
                if self.b[self.k] in "lsz": self.k += 1
            elif self.m() == 1 and self.cvc(self.k): self.setto("e")
    def step1c(self):
        if self.ends("y") and self.vowelinstem():
            self.b = self.b[:self.k] + 'i' + self.b[self.k+1:]
    def step2(self):
        if self.k < 1: return
        ch = self.b[self.k-1]
        # very abbreviated table
        rules = {
            'a':[("ational","ate"),("tional","tion")],
            'c':[("enci","ence"),("anci","ance")],
            'e':[("izer","ize")],
            'l':[("bli","ble"),("alli","al"),("entli","ent"),("eli","e"),("ousli","ous")],
            'o':[("ization","ize"),("ation","ate"),("ator","ate")],
            's':[("alism","al"),("iveness","ive"),("fulness","ful"),("ousness","ous")],
            't':[("aliti","al"),("iviti","ive"),("biliti","ble")],
            'g':[("logi","log")]
        }
        for s,r in rules.get(ch, []):
            if self.ends(s): self.r(r); return
    def step3(self):
        if self.k < 1: return
        ch = self.b[self.k]
        rules = {
            'e':[("icate","ic"),("ative",""),("alize","al")],
            'i':[("iciti","ic")],
            'l':[("ical","ic"),("ful","")],
            's':[("ness","")]
        }
        for s,r in rules.get(ch, []):
            if self.ends(s): self.r(r); return
    def step4(self):
        if self.k < 1: return
        ch = self.b[self.k-1]
        suffixes = {
            'a':["al"],'c':["ance","ence"],'e':["er"],'i':["ic"],'l':["able","ible"],
            'n':["ant","ement","ment","ent"],'o':["ion","ou"],'s':["ism"],
            't':["ate","iti"],'u':["ous"],'v':["ive"],'z':["ize"]
        }
        for s in suffixes.get(ch, []):
            if self.ends(s):
                if s == "ion":
                    if self.j >= 0 and self.b[self.j] in "st":
                        if self.m() > 1: self.k = self.j
                else:
                    if self.m() > 1: self.k = self.j
                return
    def step5(self):
        self.j = self.k
        if self.b[self.k] == 'e':
            a = self.m()
            if a > 1 or (a == 1 and not self.cvc(self.k-1)): self.k -= 1
        if self.b[self.k] == 'l' and self.doublec(self.k) and self.m() > 1:
            self.k -= 1
    def stem(self, p):
        if len(p) <= 2: return p
        self.b = p; self.k = len(p)-1; self.k0 = 0
        self.step1ab(); self.step1c(); self.step2(); self.step3(); self.step4(); self.step5()
        return self.b[self.k0:self.k+1]

stemmer = PorterStemmer()

# stopword list
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been before being below
between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during
each few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's
hers herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's
me more most mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that that's the their
theirs them themselves then there there's these they they'd they'll they're they've this those through
to too under until up very was wasn't we we'd we'll we're we've were weren't what what's when when's
where where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're
you've your yours yourself yourselves
""".split())

# Build CORPUS rows
print("   building CORPUS rows...")
CORPUS_rows = []
for (kw, author, doc_id, s_idx, t_idx, tok) in records:
    term = tok.lower()
    pos  = rule_pos(tok)
    grp  = POS_GROUP.get(pos, "Other")
    CORPUS_rows.append((kw, author, doc_id, s_idx, t_idx, tok, term, pos, grp))

CORPUS = pd.DataFrame(CORPUS_rows, columns=[
    "keyword","author","doc_id","sent_num","token_num","token_str","term_str","pos","pos_group"
])
print(f"   CORPUS rows: {len(CORPUS):,}")

# ---------- 5. VOCAB ----------
print("[5/6] Building VOCAB...")
n_docs = CORPUS["doc_id"].nunique()
term_counts = CORPUS["term_str"].value_counts()
df_counts   = CORPUS.groupby("term_str")["doc_id"].nunique()

# pos majority
pos_majority = (CORPUS.groupby(["term_str","pos"]).size()
                .reset_index(name="c")
                .sort_values(["term_str","c"], ascending=[True,False])
                .drop_duplicates("term_str")
                .set_index("term_str")["pos"])
posg_majority = (CORPUS.groupby(["term_str","pos_group"]).size()
                 .reset_index(name="c")
                 .sort_values(["term_str","c"], ascending=[True,False])
                 .drop_duplicates("term_str")
                 .set_index("term_str")["pos_group"])

vocab_terms = sorted(term_counts.index)
total_n = int(term_counts.sum())
vocab_rows = []
for term in vocab_terms:
    n = int(term_counts[term])
    p = n / total_n
    df_t = int(df_counts[term])
    dfidf = (n / total_n) * math.log(n_docs / max(1, df_t))   # weighting for selection
    stem = stemmer.stem(term)
    is_stop = term in STOPWORDS
    vocab_rows.append((term, n, p, df_t, dfidf, stem,
                       pos_majority.get(term, "NN"),
                       posg_majority.get(term, "Noun"),
                       is_stop))

VOCAB = pd.DataFrame(vocab_rows, columns=[
    "term_str","n","p","df","dfidf","porter_stem","max_pos","max_pos_group","stop"
])
# add rank index 'i' -- by frequency descending
VOCAB = VOCAB.sort_values("n", ascending=False).reset_index(drop=True)
VOCAB["i"] = np.arange(len(VOCAB))
VOCAB = VOCAB[["i","term_str","n","p","df","dfidf","porter_stem","max_pos","max_pos_group","stop"]]
print(f"   VOCAB rows: {len(VOCAB):,}   total tokens: {total_n:,}")

# ---------- 6. Save ----------
print("[6/6] Writing CORPUS.csv and VOCAB.csv ...")
CORPUS.to_csv(f"{DATA}/CORPUS.csv", sep="|", index=False)
VOCAB.to_csv(f"{DATA}/VOCAB.csv", sep="|", index=False)

# Summary stats
summary = {
    "n_posts": int(len(LIB_OUT)),
    "n_tokens": int(len(CORPUS)),
    "n_terms": int(len(VOCAB)),
    "n_authors": int(LIB_OUT["author"].nunique()),
    "n_keywords": int(LIB_OUT["keyword"].nunique()),
    "avg_post_chars": float(LIB_OUT["char_len"].mean()),
    "date_min": str(LIB_OUT["date"].min()),
    "date_max": str(LIB_OUT["date"].max()),
}
import json
with open(f"{DATA}/_ingest_summary.json","w") as f:
    json.dump(summary, f, indent=2)
print("done. summary:", summary)

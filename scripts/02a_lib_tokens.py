"""02a — Build LIB and a raw token list (saved as pickle)."""
import os, re, pickle, time
import numpy as np, pandas as pd

DATA = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"
t0=time.time()
df = pd.read_csv(f"{DATA}/_raw_sample.csv", low_memory=False)
df = df[df["status"].notna() & (df["status"].astype(str).str.strip().str.len() > 5)]
TARGET=30000
if len(df) > TARGET: df = df.sample(TARGET, random_state=42).reset_index(drop=True)
df["doc_id"] = np.arange(len(df))
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df["date"] = df["timestamp"].dt.date.astype(str)
df["year_month"] = df["timestamp"].dt.strftime("%Y-%m")
df["text"] = df["status"].astype(str)
df["char_len"] = df["text"].str.len()
df["word_len"] = df["text"].str.split().str.len()
LIB = df[["doc_id","external_id","author_username","Keyword","timestamp","date","year_month",
          "like_count","reply_count","retruth_count","is_quote","is_retruth","is_reply",
          "char_len","word_len","text"]].rename(
    columns={"author_username":"author","Keyword":"keyword","external_id":"post_id"})
LIB.to_csv(f"{DATA}/LIB.csv", sep="|", index=False)
print(f"[a] LIB rows={len(LIB):,} t={time.time()-t0:.1f}s")

HTML_RE  = re.compile(r"<[^>]+>")
ENTITY_RE= re.compile(r"&[a-z]+;|&#\d+;")
URL_RE   = re.compile(r"https?://\S+|www\.\S+")
SENT_RE  = re.compile(r"(?<=[\.!\?])\s+|\n+")
WORD_RE  = re.compile(r"[A-Za-z][A-Za-z\-']{1,}")

def clean(s):
    s = HTML_RE.sub(" ", s)
    s = ENTITY_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    return s

t0=time.time()
records=[]
for kw, author, doc_id, txt in zip(LIB.keyword, LIB.author, LIB.doc_id, LIB.text):
    s = clean(str(txt))
    sents = [x.strip() for x in SENT_RE.split(s) if x.strip()]
    for s_idx, sent in enumerate(sents):
        toks = WORD_RE.findall(sent)
        for t_idx, tok in enumerate(toks):
            records.append((kw, author, int(doc_id), s_idx, t_idx, tok))
print(f"[a] tokens={len(records):,} t={time.time()-t0:.1f}s")
with open(f"{DATA}/_tokens.pkl","wb") as f:
    pickle.dump(records, f, protocol=4)
print(f"[a] saved tokens.pkl")

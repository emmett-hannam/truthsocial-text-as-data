"""02b — Vectorized tokenization. Builds CORPUS table (token_str, term_str)."""
import os, re, time, pickle
import numpy as np, pandas as pd

DATA = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"
HTML_RE  = re.compile(r"<[^>]+>")
ENTITY_RE= re.compile(r"&[a-z]+;|&#\d+;")
URL_RE   = re.compile(r"https?://\S+|www\.\S+")
SENT_RE  = re.compile(r"(?<=[\.!\?])\s+|\n+")
WORD_RE  = re.compile(r"[A-Za-z][A-Za-z\-']{1,}")

t0=time.time()
LIB = pd.read_csv(f"{DATA}/LIB.csv", sep="|", low_memory=False)
print(f"LIB rows={len(LIB):,} t={time.time()-t0:.1f}s")

t0=time.time()
text = LIB["text"].astype(str).str.replace(HTML_RE," ", regex=True)\
                              .str.replace(ENTITY_RE," ", regex=True)\
                              .str.replace(URL_RE," ", regex=True)
print(f"clean t={time.time()-t0:.1f}s")

t0=time.time()
sents = text.str.split(SENT_RE)
sents_df = sents.explode().reset_index().rename(columns={"index":"doc_idx"})
sents_df.columns = ["doc_idx","sent"]
sents_df["sent"] = sents_df["sent"].fillna("").astype(str)
sents_df = sents_df[sents_df["sent"].str.strip().str.len()>0].reset_index(drop=True)
sents_df["sent_num"] = sents_df.groupby("doc_idx").cumcount()
print(f"sents t={time.time()-t0:.1f}s")

t0=time.time()
sents_df["toks"] = sents_df["sent"].str.findall(WORD_RE)
toks = sents_df[["doc_idx","sent_num","toks"]].explode("toks", ignore_index=True)
toks = toks[toks["toks"].notna()].reset_index(drop=True)
toks["token_num"] = toks.groupby(["doc_idx","sent_num"]).cumcount()
toks = toks.rename(columns={"toks":"token_str"})
toks["term_str"] = toks["token_str"].str.lower()
print(f"tokens t={time.time()-t0:.1f}s rows={len(toks):,}")

t0=time.time()
LIB_small = LIB[["doc_id","author","keyword"]].rename(columns={"doc_id":"doc_idx"})
out = toks.merge(LIB_small, on="doc_idx", how="left")
out = out.rename(columns={"doc_idx":"doc_id"})
out = out[["keyword","author","doc_id","sent_num","token_num","token_str","term_str"]]
print(f"merged t={time.time()-t0:.1f}s")

# write as pickle which is much faster than CSV
t0=time.time()
out.to_pickle(f"{DATA}/_corpus_notags.pkl")
print(f"wrote pkl rows={len(out):,} t={time.time()-t0:.1f}s")

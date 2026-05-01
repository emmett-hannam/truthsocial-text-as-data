"""02e — Single concat to CORPUS.pkl, then write CORPUS.csv via fast row writing."""
import os, glob, time, csv
import pandas as pd, numpy as np

DATA = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"
HTML_NOISE = {"nbsp","status-link","mention","class","u-url","href","rel","noopener","noreferrer",
              "target","blank","aria","hashtag","div","span","amp","quot","apos","lt","gt",
              "p-id","img","br","ref","data-id","style","type","src","alt","www","com","http","https"}

t0=time.time()
parts=[]
for fp in sorted(glob.glob(f"{DATA}/_corpus_chunks/chunk_*.pkl")):
    parts.append(pd.read_pickle(fp))
df = pd.concat(parts, ignore_index=True)
print(f"concat {len(df):,} t={time.time()-t0:.1f}s")

t0=time.time()
mask = ~df["term_str"].isin(HTML_NOISE) & (df["term_str"].str.len() >= 2)
df = df[mask].reset_index(drop=True)
df["token_num"] = df.groupby(["doc_id","sent_num"]).cumcount()
print(f"filter+renumber {len(df):,} t={time.time()-t0:.1f}s")

t0=time.time()
df.to_pickle(f"{DATA}/CORPUS.pkl")
print(f"pkl t={time.time()-t0:.1f}s")

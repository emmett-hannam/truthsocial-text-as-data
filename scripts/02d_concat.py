"""02d — Concat chunk pickles into CORPUS.csv. Resumable via env vars."""
import os, glob, time, sys
import pandas as pd

DATA = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"
HTML_NOISE = {"nbsp","status-link","mention","class","u-url","href","rel","noopener","noreferrer",
              "target","blank","aria","hashtag","div","span","amp","quot","apos","lt","gt",
              "p-id","img","br","ref","data-id","style","type","src","alt","www","com","http","https"}

OUT = f"{DATA}/CORPUS.csv"
START = int(os.environ.get("START","0"))
END   = int(os.environ.get("END","99"))
chunks = sorted(glob.glob(f"{DATA}/_corpus_chunks/chunk_*.pkl"))

write_mode = "w" if START == 0 else "a"
write_header = (START == 0)

total_written = 0
for i, fp in enumerate(chunks):
    if i < START or i > END: continue
    t0 = time.time()
    df = pd.read_pickle(fp)
    n0 = len(df)
    df = df[~df["term_str"].isin(HTML_NOISE) & (df["term_str"].str.len() >= 2)].copy()
    df["token_num"] = df.groupby(["doc_id","sent_num"]).cumcount()
    df.to_csv(OUT, sep="|", index=False, mode=write_mode, header=write_header)
    write_mode = "a"; write_header = False
    total_written += len(df)
    print(f"chunk {i}: {n0:,} -> {len(df):,} written; total this run={total_written:,} t={time.time()-t0:.1f}s")

print("done")

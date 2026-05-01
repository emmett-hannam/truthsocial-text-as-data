"""02c — Chunked vectorized parse of LIB into CORPUS, with POS + stem.

Processes posts in batches. Saves each batch's CORPUS rows to data/_corpus_chunks/.
Then a separate script can concat + dedupe.
"""
import os, re, sys, time, pickle
import numpy as np, pandas as pd

DATA = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"
CHUNK_DIR = f"{DATA}/_corpus_chunks"
os.makedirs(CHUNK_DIR, exist_ok=True)

HTML_RE  = re.compile(r"<[^>]+>")
ENTITY_RE= re.compile(r"&[a-z]+;|&#\d+;")
URL_RE   = re.compile(r"https?://\S+|www\.\S+")
SENT_RE  = re.compile(r"(?<=[\.!\?])\s+|\n+")
WORD_RE  = re.compile(r"[A-Za-z][A-Za-z\-']{1,}")

# POS rules
PRON={"i":"PRP","me":"PRP","my":"PRP$","you":"PRP","your":"PRP$","he":"PRP","him":"PRP","his":"PRP$","she":"PRP","her":"PRP","it":"PRP","its":"PRP$","we":"PRP","us":"PRP","our":"PRP$","they":"PRP","them":"PRP","their":"PRP$"}
PREP={"in":"IN","on":"IN","at":"IN","by":"IN","with":"IN","about":"IN","against":"IN","into":"IN","through":"IN","during":"IN","before":"IN","after":"IN","above":"IN","below":"IN","from":"IN","up":"IN","down":"IN","over":"IN","under":"IN","of":"IN","to":"TO","as":"IN","than":"IN","if":"IN","while":"IN"}
CONJ={"and":"CC","or":"CC","but":"CC","nor":"CC","so":"CC","yet":"CC","because":"IN"}
MODAL={"can":"MD","could":"MD","will":"MD","would":"MD","shall":"MD","should":"MD","may":"MD","might":"MD","must":"MD"}
BE={"be":"VB","is":"VBZ","am":"VBP","are":"VBP","was":"VBD","were":"VBD","been":"VBN","being":"VBG"}
HAVE={"have":"VBP","has":"VBZ","had":"VBD","having":"VBG"}
DO={"do":"VBP","does":"VBZ","did":"VBD","doing":"VBG","done":"VBN"}
WH={"who":"WP","whom":"WP","whose":"WP$","what":"WP","which":"WDT","when":"WRB","where":"WRB","why":"WRB","how":"WRB","that":"WDT"}
DET={"a":"DT","an":"DT","the":"DT","this":"DT","these":"DT","those":"DT","some":"DT","any":"DT","all":"DT","no":"DT","every":"DT"}
NEG={"not":"RB","never":"RB"}
SPECIAL={**PRON,**PREP,**CONJ,**MODAL,**BE,**HAVE,**DO,**WH,**DET,**NEG}

def rule_pos(t):
    s=t.lower()
    if s in SPECIAL: return SPECIAL[s]
    if s.endswith("'s"): return "POS"
    if s.endswith("ly") and len(s)>4: return "RB"
    if s.endswith("ing") and len(s)>4: return "VBG"
    if s.endswith("ed") and len(s)>3:  return "VBD"
    if s.endswith("est") and len(s)>4: return "JJS"
    if s.endswith("er") and len(s)>3:  return "JJR"
    if s.endswith(("ous","ful","less","ive","able","ible","al","ic","ish")) and len(s)>5: return "JJ"
    if s.endswith("s") and not s.endswith("ss") and len(s)>3: return "NNS"
    return "NN"

POS_GROUP = {"NN":"Noun","NNS":"Noun","NNP":"Noun","NNPS":"Noun","VB":"Verb","VBD":"Verb","VBG":"Verb","VBN":"Verb","VBP":"Verb","VBZ":"Verb","MD":"Verb","JJ":"Adjective","JJR":"Adjective","JJS":"Adjective","RB":"Adverb","RBR":"Adverb","RBS":"Adverb","PRP":"Pronoun","PRP$":"Pronoun","WP":"Pronoun","WP$":"Pronoun","DT":"Determiner","WDT":"Determiner","IN":"Preposition","TO":"Preposition","CC":"Conjunction","WRB":"Adverb","POS":"Punct"}

def process_batch(LIB_b, batch_id):
    LIB_b = LIB_b.reset_index(drop=True)
    text = LIB_b["text"].astype(str).str.replace(HTML_RE," ", regex=True)\
                                    .str.replace(ENTITY_RE," ", regex=True)\
                                    .str.replace(URL_RE," ", regex=True)
    sents = text.str.split(SENT_RE)
    sents_df = sents.explode().reset_index().rename(columns={"index":"_pos"})
    sents_df.columns=["_pos","sent"]
    sents_df["sent"] = sents_df["sent"].fillna("")
    sents_df = sents_df[sents_df["sent"].str.strip().str.len()>0].reset_index(drop=True)
    # map _pos (positional in LIB_b) back to actual doc_id
    pos_to_did = LIB_b["doc_id"].values
    sents_df["doc_id"] = pos_to_did[sents_df["_pos"].values]
    sents_df["sent_num"] = sents_df.groupby("doc_id").cumcount()
    sents_df["toks"] = sents_df["sent"].str.findall(WORD_RE)
    toks = sents_df[["doc_id","sent_num","toks"]].explode("toks", ignore_index=True)
    toks = toks[toks["toks"].notna()].reset_index(drop=True)
    toks["token_num"] = toks.groupby(["doc_id","sent_num"]).cumcount()
    toks = toks.rename(columns={"toks":"token_str"})
    toks["term_str"] = toks["token_str"].str.lower()
    # POS
    pos_arr = np.array([rule_pos(t) for t in toks["token_str"].values], dtype=object)
    grp_arr = np.array([POS_GROUP.get(p,"Other") for p in pos_arr], dtype=object)
    toks["pos"] = pos_arr
    toks["pos_group"] = grp_arr
    # join author/keyword
    LIB_small = LIB_b[["doc_id","author","keyword"]]
    toks = toks.merge(LIB_small, on="doc_id", how="left")
    toks = toks[["keyword","author","doc_id","sent_num","token_num","token_str","term_str","pos","pos_group"]]
    toks.to_pickle(f"{CHUNK_DIR}/chunk_{batch_id:03d}.pkl")
    return len(toks)

if __name__ == "__main__":
    BATCH_SIZE = int(os.environ.get("BATCH_SIZE","6000"))
    BATCHES_THIS_RUN = int(os.environ.get("BATCHES","2"))
    START = int(os.environ.get("START","0"))
    LIB = pd.read_csv(f"{DATA}/LIB.csv", sep="|", low_memory=False)
    print(f"LIB rows={len(LIB):,}")
    n_total = (len(LIB) + BATCH_SIZE - 1) // BATCH_SIZE
    end = min(START + BATCHES_THIS_RUN, n_total)
    for i in range(START, end):
        t0=time.time()
        lo = i*BATCH_SIZE; hi = min(lo+BATCH_SIZE, len(LIB))
        b = LIB.iloc[lo:hi]
        n = process_batch(b, i)
        print(f"batch {i+1}/{n_total} rows {lo}:{hi} -> {n:,} tokens in {time.time()-t0:.1f}s")
    print("done batches", START, "-", end-1)

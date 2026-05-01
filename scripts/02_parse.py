"""
02_parse.py — Tokenize sampled posts into LIB, CORPUS, VOCAB.

Inputs:  data/_raw_sample.csv
Outputs: data/LIB.csv, data/CORPUS.csv, data/VOCAB.csv  (all |-delimited)
"""
import os, re, math, json, time, random
import numpy as np, pandas as pd
from collections import Counter

random.seed(42); np.random.seed(42)
DATA = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"

# --------- 1) load sampled posts, downsample, build LIB ----------
print("[1/5] loading sample...")
df = pd.read_csv(f"{DATA}/_raw_sample.csv", low_memory=False)
df = df[df["status"].notna() & (df["status"].astype(str).str.strip().str.len() > 5)]

# keep all sampled posts (~27K) to stay in 500K-2M token range after HTML cleanup
TARGET_POSTS = 30000
if len(df) > TARGET_POSTS:
    df = df.sample(TARGET_POSTS, random_state=42).reset_index(drop=True)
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
print(f"   LIB rows={len(LIB):,}  authors={LIB.author.nunique():,}  keywords={LIB.keyword.nunique()}")

# --------- 2) tokenize + sentence split ----------
print("[2/5] tokenizing...")
HASH_RE  = re.compile(r"#(\w+)")
URL_RE   = re.compile(r"https?://\S+|www\.\S+")
HTML_RE  = re.compile(r"<[^>]+>")           # strips full tags including attributes
ENTITY_RE= re.compile(r"&[a-z]+;|&#\d+;")    # &nbsp; &amp; &#39; etc.
SENT_RE  = re.compile(r"(?<=[\.!\?])\s+|\n+")
WORD_RE  = re.compile(r"[A-Za-z][A-Za-z\-']{1,}")

def clean(s):
    s = HTML_RE.sub(" ", s)
    s = ENTITY_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    return s

t0 = time.time()
records = []
for kw, author, doc_id, txt in zip(LIB["keyword"], LIB["author"], LIB["doc_id"], LIB["text"]):
    s = clean(str(txt))
    sents = [x.strip() for x in SENT_RE.split(s) if x.strip()]
    for s_idx, sent in enumerate(sents):
        toks = WORD_RE.findall(sent)
        for t_idx, tok in enumerate(toks):
            records.append((kw, author, doc_id, s_idx, t_idx, tok))
print(f"   tokens={len(records):,}  t={time.time()-t0:.1f}s")

# --------- 3) POS + lower + stem ----------
print("[3/5] tagging POS / stemming...")
PRON={"i":"PRP","me":"PRP","my":"PRP$","you":"PRP","your":"PRP$","he":"PRP","him":"PRP","his":"PRP$",
      "she":"PRP","her":"PRP","it":"PRP","its":"PRP$","we":"PRP","us":"PRP","our":"PRP$",
      "they":"PRP","them":"PRP","their":"PRP$"}
PREP={"in":"IN","on":"IN","at":"IN","by":"IN","with":"IN","about":"IN","against":"IN","into":"IN",
      "through":"IN","during":"IN","before":"IN","after":"IN","above":"IN","below":"IN","from":"IN",
      "up":"IN","down":"IN","over":"IN","under":"IN","of":"IN","to":"TO","as":"IN","than":"IN",
      "if":"IN","while":"IN"}
CONJ={"and":"CC","or":"CC","but":"CC","nor":"CC","so":"CC","yet":"CC","because":"IN"}
MODAL={"can":"MD","could":"MD","will":"MD","would":"MD","shall":"MD","should":"MD","may":"MD",
       "might":"MD","must":"MD"}
BE={"be":"VB","is":"VBZ","am":"VBP","are":"VBP","was":"VBD","were":"VBD","been":"VBN","being":"VBG"}
HAVE={"have":"VBP","has":"VBZ","had":"VBD","having":"VBG"}
DO={"do":"VBP","does":"VBZ","did":"VBD","doing":"VBG","done":"VBN"}
WH={"who":"WP","whom":"WP","whose":"WP$","what":"WP","which":"WDT","when":"WRB","where":"WRB",
    "why":"WRB","how":"WRB","that":"WDT"}
DET={"a":"DT","an":"DT","the":"DT","this":"DT","these":"DT","those":"DT","some":"DT","any":"DT",
     "all":"DT","no":"DT","every":"DT"}
NEG={"not":"RB","never":"RB"}
SPECIAL={**PRON, **PREP, **CONJ, **MODAL, **BE, **HAVE, **DO, **WH, **DET, **NEG}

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

POS_GROUP = {"NN":"Noun","NNS":"Noun","NNP":"Noun","NNPS":"Noun",
             "VB":"Verb","VBD":"Verb","VBG":"Verb","VBN":"Verb","VBP":"Verb","VBZ":"Verb","MD":"Verb",
             "JJ":"Adjective","JJR":"Adjective","JJS":"Adjective",
             "RB":"Adverb","RBR":"Adverb","RBS":"Adverb",
             "PRP":"Pronoun","PRP$":"Pronoun","WP":"Pronoun","WP$":"Pronoun",
             "DT":"Determiner","WDT":"Determiner",
             "IN":"Preposition","TO":"Preposition","CC":"Conjunction","WRB":"Adverb",
             "POS":"Punct"}

# --- Porter stemmer (compact) ---
class Porter:
    def __init__(self): self.b=""; self.k=0; self.k0=0; self.j=0
    def cons(self,i):
        c=self.b[i]
        if c in "aeiou": return False
        if c=='y': return True if i==self.k0 else not self.cons(i-1)
        return True
    def m(self):
        n=0; i=self.k0
        while True:
            if i>self.j: return n
            if not self.cons(i): break
            i+=1
        i+=1
        while True:
            while True:
                if i>self.j: return n
                if self.cons(i): break
                i+=1
            i+=1; n+=1
            while True:
                if i>self.j: return n
                if not self.cons(i): break
                i+=1
            i+=1
    def vowelinstem(self):
        return any(not self.cons(i) for i in range(self.k0,self.j+1))
    def doublec(self,j):
        return j>=self.k0+1 and self.b[j]==self.b[j-1] and self.cons(j)
    def cvc(self,i):
        if i<self.k0+2 or not self.cons(i) or self.cons(i-1) or not self.cons(i-2): return False
        return self.b[i] not in "wxy"
    def ends(self,s):
        L=len(s)
        if s[-1]!=self.b[self.k] or L>self.k-self.k0+1: return False
        if self.b[self.k-L+1:self.k+1]!=s: return False
        self.j=self.k-L; return True
    def setto(self,s):
        self.b=self.b[:self.j+1]+s+self.b[self.j+len(s)+1:]
        self.k=self.j+len(s)
    def r(self,s):
        if self.m()>0: self.setto(s)
    def step1ab(self):
        if self.b[self.k]=='s':
            if self.ends("sses"): self.k-=2
            elif self.ends("ies"): self.setto("i")
            elif self.b[self.k-1]!='s': self.k-=1
        if self.ends("eed"):
            if self.m()>0: self.k-=1
        elif (self.ends("ed") or self.ends("ing")) and self.vowelinstem():
            self.k=self.j
            if self.ends("at"): self.setto("ate")
            elif self.ends("bl"): self.setto("ble")
            elif self.ends("iz"): self.setto("ize")
            elif self.doublec(self.k):
                self.k-=1
                if self.b[self.k] in "lsz": self.k+=1
            elif self.m()==1 and self.cvc(self.k): self.setto("e")
    def step1c(self):
        if self.ends("y") and self.vowelinstem():
            self.b=self.b[:self.k]+'i'+self.b[self.k+1:]
    def step2(self):
        if self.k<1: return
        ch=self.b[self.k-1]
        rules={'a':[("ational","ate"),("tional","tion")],
               'c':[("enci","ence"),("anci","ance")],
               'e':[("izer","ize")],
               'l':[("bli","ble"),("alli","al"),("entli","ent"),("eli","e"),("ousli","ous")],
               'o':[("ization","ize"),("ation","ate"),("ator","ate")],
               's':[("alism","al"),("iveness","ive"),("fulness","ful"),("ousness","ous")],
               't':[("aliti","al"),("iviti","ive"),("biliti","ble")],
               'g':[("logi","log")]}
        for s,r in rules.get(ch,[]):
            if self.ends(s): self.r(r); return
    def step3(self):
        if self.k<1: return
        ch=self.b[self.k]
        rules={'e':[("icate","ic"),("ative",""),("alize","al")],
               'i':[("iciti","ic")],
               'l':[("ical","ic"),("ful","")],
               's':[("ness","")]}
        for s,r in rules.get(ch,[]):
            if self.ends(s): self.r(r); return
    def step4(self):
        if self.k<1: return
        ch=self.b[self.k-1]
        sufs={'a':["al"],'c':["ance","ence"],'e':["er"],'i':["ic"],'l':["able","ible"],
              'n':["ant","ement","ment","ent"],'o':["ion","ou"],'s':["ism"],
              't':["ate","iti"],'u':["ous"],'v':["ive"],'z':["ize"]}
        for s in sufs.get(ch,[]):
            if self.ends(s):
                if s=="ion":
                    if self.j>=0 and self.b[self.j] in "st" and self.m()>1: self.k=self.j
                else:
                    if self.m()>1: self.k=self.j
                return
    def step5(self):
        self.j=self.k
        if self.b[self.k]=='e':
            a=self.m()
            if a>1 or (a==1 and not self.cvc(self.k-1)): self.k-=1
        if self.b[self.k]=='l' and self.doublec(self.k) and self.m()>1: self.k-=1
    def stem(self,p):
        if len(p)<=2: return p
        self.b=p; self.k=len(p)-1; self.k0=0
        self.step1ab(); self.step1c(); self.step2(); self.step3(); self.step4(); self.step5()
        return self.b[self.k0:self.k+1]

stemmer=Porter()
STOPWORDS=set("""a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing don't down during each few for from further had
has have having he her here hers herself him himself his how i if in into is it its itself just like
me more most my myself no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then there these they this
those through to too under until up upon very was we were what when where which while who whom why
will with would you your yours yourself yourselves""".split())

# Build CORPUS
print("[3.5/5] building CORPUS...")
t0=time.time()
data = []
for (kw, author, doc_id, s_idx, t_idx, tok) in records:
    term = tok.lower()
    pos  = rule_pos(tok)
    grp  = POS_GROUP.get(pos,"Other")
    data.append((kw, author, doc_id, s_idx, t_idx, tok, term, pos, grp))
CORPUS = pd.DataFrame(data, columns=["keyword","author","doc_id","sent_num","token_num",
                                     "token_str","term_str","pos","pos_group"])
print(f"   CORPUS rows={len(CORPUS):,} t={time.time()-t0:.1f}s")

CORPUS.to_csv(f"{DATA}/CORPUS.csv", sep="|", index=False)

# --------- 4) VOCAB ----------
print("[4/5] building VOCAB...")
t0=time.time()
n_docs = CORPUS["doc_id"].nunique()
term_n = CORPUS["term_str"].value_counts()
df_t   = CORPUS.groupby("term_str")["doc_id"].nunique()
pos_mode = (CORPUS.groupby(["term_str","pos"]).size().reset_index(name="c")
            .sort_values(["term_str","c"], ascending=[True,False])
            .drop_duplicates("term_str").set_index("term_str")["pos"])
posg_mode= (CORPUS.groupby(["term_str","pos_group"]).size().reset_index(name="c")
            .sort_values(["term_str","c"], ascending=[True,False])
            .drop_duplicates("term_str").set_index("term_str")["pos_group"])

total = int(term_n.sum())
print("   computing dfidf + porter for each term...")
terms = term_n.index.tolist()
n_arr = term_n.values.astype(int)
df_arr= df_t.reindex(terms).values.astype(int)
p_arr = n_arr/total
log_dfidf = (n_arr/total) * np.log(n_docs/np.maximum(1,df_arr))

stems = [stemmer.stem(t) for t in terms]
pos_  = [pos_mode.get(t,"NN") for t in terms]
posg_ = [posg_mode.get(t,"Noun") for t in terms]
stop_ = [t in STOPWORDS for t in terms]

VOCAB = pd.DataFrame({
    "term_str": terms,
    "n": n_arr, "p": p_arr, "df": df_arr, "dfidf": log_dfidf,
    "porter_stem": stems, "max_pos": pos_, "max_pos_group": posg_, "stop": stop_
}).sort_values("n", ascending=False).reset_index(drop=True)
VOCAB["i"] = np.arange(len(VOCAB))
VOCAB = VOCAB[["i","term_str","n","p","df","dfidf","porter_stem","max_pos","max_pos_group","stop"]]
VOCAB.to_csv(f"{DATA}/VOCAB.csv", sep="|", index=False)
print(f"   VOCAB rows={len(VOCAB):,}  total_tokens={total:,} t={time.time()-t0:.1f}s")

# --------- 5) summary ----------
top20_dfidf = (VOCAB[~VOCAB["stop"]].sort_values("dfidf", ascending=False).head(20)["term_str"].tolist())
summary = {
    "n_posts": int(len(LIB)),
    "n_tokens": int(len(CORPUS)),
    "n_terms": int(len(VOCAB)),
    "n_authors": int(LIB["author"].nunique()),
    "n_keywords": int(LIB["keyword"].nunique()),
    "avg_post_chars": float(LIB["char_len"].mean()),
    "date_min": str(LIB["date"].min()),
    "date_max": str(LIB["date"].max()),
    "top20_dfidf_terms": top20_dfidf
}
with open(f"{DATA}/_ingest_summary.json","w") as f:
    json.dump(summary, f, indent=2)
print("[5/5] done.", summary)

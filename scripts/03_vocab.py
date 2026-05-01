"""
03_vocab.py — Build VOCAB.csv from CORPUS.csv (Porter stem + stop + dfidf).
"""
import os, json, time
import numpy as np, pandas as pd

DATA = "/sessions/sleepy-hopeful-ramanujan/mnt/GM/TruthSocial_TextAsData/data"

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
    def vowelinstem(self): return any(not self.cons(i) for i in range(self.k0,self.j+1))
    def doublec(self,j): return j>=self.k0+1 and self.b[j]==self.b[j-1] and self.cons(j)
    def cvc(self,i):
        if i<self.k0+2 or not self.cons(i) or self.cons(i-1) or not self.cons(i-2): return False
        return self.b[i] not in "wxy"
    def ends(self,s):
        L=len(s)
        if s[-1]!=self.b[self.k] or L>self.k-self.k0+1: return False
        if self.b[self.k-L+1:self.k+1]!=s: return False
        self.j=self.k-L; return True
    def setto(self,s):
        self.b=self.b[:self.j+1]+s+self.b[self.j+len(s)+1:]; self.k=self.j+len(s)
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
        rules={'a':[("ational","ate"),("tional","tion")],'c':[("enci","ence"),("anci","ance")],
               'e':[("izer","ize")],'l':[("bli","ble"),("alli","al"),("entli","ent"),("eli","e"),("ousli","ous")],
               'o':[("ization","ize"),("ation","ate"),("ator","ate")],
               's':[("alism","al"),("iveness","ive"),("fulness","ful"),("ousness","ous")],
               't':[("aliti","al"),("iviti","ive"),("biliti","ble")],'g':[("logi","log")]}
        for s,r in rules.get(ch,[]):
            if self.ends(s): self.r(r); return
    def step3(self):
        if self.k<1: return
        ch=self.b[self.k]
        rules={'e':[("icate","ic"),("ative",""),("alize","al")],'i':[("iciti","ic")],
               'l':[("ical","ic"),("ful","")],'s':[("ness","")]}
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

print("[1/3] loading CORPUS...")
t0=time.time()
CORPUS = pd.read_csv(f"{DATA}/CORPUS.csv", sep="|", low_memory=False)
print(f"   loaded {len(CORPUS):,} rows in {time.time()-t0:.1f}s")

print("[2/3] aggregating term stats...")
t0=time.time()
n_docs = CORPUS["doc_id"].nunique()
term_n = CORPUS["term_str"].value_counts()
df_t   = CORPUS.groupby("term_str")["doc_id"].nunique()
print(f"   {len(term_n):,} unique terms in {time.time()-t0:.1f}s")

print("[2.5/3] majority POS per term...")
t0=time.time()
g = CORPUS.groupby(["term_str","pos"]).size().reset_index(name="c")
pos_mode = g.sort_values(["term_str","c"], ascending=[True,False]).drop_duplicates("term_str").set_index("term_str")["pos"]
g2 = CORPUS.groupby(["term_str","pos_group"]).size().reset_index(name="c")
posg_mode= g2.sort_values(["term_str","c"], ascending=[True,False]).drop_duplicates("term_str").set_index("term_str")["pos_group"]
print(f"   t={time.time()-t0:.1f}s")

print("[3/3] computing dfidf, porter stems...")
t0=time.time()
total = int(term_n.sum())
terms = term_n.index.tolist()
n_arr = term_n.values.astype(int)
df_arr= df_t.reindex(terms).values.astype(int)
p_arr = n_arr/total
dfidf = (n_arr/total) * np.log(n_docs/np.maximum(1,df_arr))
stems = [stemmer.stem(t) for t in terms]
pos_  = [pos_mode.get(t,"NN") for t in terms]
posg_ = [posg_mode.get(t,"Noun") for t in terms]
stop_ = [t in STOPWORDS for t in terms]
VOCAB = pd.DataFrame({"term_str":terms,"n":n_arr,"p":p_arr,"df":df_arr,"dfidf":dfidf,
                      "porter_stem":stems,"max_pos":pos_,"max_pos_group":posg_,"stop":stop_})
VOCAB = VOCAB.sort_values("n", ascending=False).reset_index(drop=True)
VOCAB["i"] = np.arange(len(VOCAB))
VOCAB = VOCAB[["i","term_str","n","p","df","dfidf","porter_stem","max_pos","max_pos_group","stop"]]
VOCAB.to_csv(f"{DATA}/VOCAB.csv", sep="|", index=False)
print(f"   wrote VOCAB.csv  rows={len(VOCAB):,}  total_tokens={total:,} t={time.time()-t0:.1f}s")

# summary
top20 = VOCAB[~VOCAB["stop"]].sort_values("dfidf", ascending=False).head(20)["term_str"].tolist()
LIB = pd.read_csv(f"{DATA}/LIB.csv", sep="|", low_memory=False)
summary = {
    "n_posts": int(len(LIB)),
    "n_tokens": int(len(CORPUS)),
    "n_terms": int(len(VOCAB)),
    "n_authors": int(LIB["author"].nunique()),
    "n_keywords": int(LIB["keyword"].nunique()),
    "avg_post_chars": float(LIB["char_len"].mean()),
    "date_min": str(LIB["date"].min()),
    "date_max": str(LIB["date"].max()),
    "top20_dfidf_terms": top20
}
with open(f"{DATA}/_ingest_summary.json","w") as f:
    json.dump(summary, f, indent=2)
print("done.", summary)

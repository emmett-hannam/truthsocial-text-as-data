"""
refresh_summary_prose.py — Reads the just-generated LDA_TOPIC.csv and PCA loadings
and updates 00_FinalProject.ipynb so the prose references the *current* topic IDs,
weights, and top words. Run AFTER `regenerate.py`.

This script is idempotent: running it again with the same LDA outputs leaves the
notebook unchanged.
"""
import os, json, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
NB   = os.path.join(ROOT, "notebooks", "00_FinalProject.ipynb")

# ---------- 1. Load latest model outputs ----------
TOPIC = pd.read_csv(f"{DATA}/LDA_TOPIC.csv", sep="|").sort_values("mean_weight", ascending=False).reset_index(drop=True)
LOAD  = pd.read_csv(f"{DATA}/PCA_LOADINGS.csv", sep="|", index_col=0)
COMP  = pd.read_csv(f"{DATA}/PCA_COMPONENTS.csv", sep="|")
SENT  = json.load(open(f"{DATA}/_sent_summary.json"))     if os.path.exists(f"{DATA}/_sent_summary.json")     else {}
ING   = json.load(open(f"{DATA}/_ingest_summary.json"))   if os.path.exists(f"{DATA}/_ingest_summary.json")   else {}

# Top-5 PC loadings
def top_n(pc, n=5, neg=False):
    s = LOAD.loc[pc].sort_values(ascending=neg)
    return s.head(n).index.tolist() if not neg else s.head(n).index.tolist()

# Best human label inference: pick first non-trivial top word
GENERIC = {"trump","maga","truth","biden","fjb","truths","usa"}
def label_for(top_words_str):
    words = [w.strip() for w in top_words_str.split(",")]
    for w in words:
        if w not in GENERIC:
            return w
    return words[0] if words else "?"

# ---------- 2. Build the new LDA section ----------
top5 = TOPIC.head(5).reset_index(drop=True)
lda_lines = ["**Top 5 words and best-guess labels for the five topics with greatest mean document weight:**\n"]
for _, row in top5.iterrows():
    tid = row["topic_id"]
    pct = row["mean_weight"] * 100
    words = [w.strip() for w in row["top_words"].split(",")][:5]
    label = label_for(row["top_words"])
    lda_lines.append(f"  - **{tid}** *({pct:.1f}% mean weight, label: **{label}**)*: `{', '.join(words)}`")
new_lda_block = "\n".join(lda_lines)

# ---------- 3. PCA component descriptions ----------
def fmt(words): return "`" + ", ".join(words) + "`"

pc1_pos = top_n("PC1", 5, neg=False); pc1_neg = top_n("PC1", 5, neg=True)
pc2_pos = top_n("PC2", 5, neg=False); pc2_neg = top_n("PC2", 5, neg=True)
pc3_pos = top_n("PC3", 5, neg=False); pc3_neg = top_n("PC3", 5, neg=True)
pc4_pos = top_n("PC4", 5, neg=False); pc4_neg = top_n("PC4", 5, neg=True)

# ---------- 4. Patch the notebook ----------
nb = json.load(open(NB))

def render(cell):
    src = cell.get("source", [])
    if isinstance(src, str): return src
    return "".join(src)

def write(cell, text):
    cell["source"] = text.splitlines(keepends=True)

n_changed = 0
for c in nb["cells"]:
    if c["cell_type"] != "markdown": continue
    src = render(c)

    # --- LDA TOPIC bullet block ---
    if "Top 5 words and best-guess labels for the five topics" in src:
        # Replace from the "Top 5..." line through the last "  - **T..." bullet
        new_src = re.sub(
            r"\*\*Top 5 words and best-guess labels[\s\S]*?(?=\n\Z|\n[^ \-])",
            new_lda_block + "\n",
            src,
            count=1
        )
        if new_src != src:
            write(c, new_src); n_changed += 1

    # --- PCA Components bullet: top-5 positive of PC1, top-5 negative of PC2 ---
    elif "Top 5 positive terms for first component" in src:
        new_src = re.sub(
            r"(\*\*Top 5 positive terms for first component:\*\* )`[^`]*`",
            r"\1" + fmt(pc1_pos), src)
        new_src = re.sub(
            r"(\*\*Top 5 negative terms for second component:\*\* )`[^`]*`",
            r"\1" + fmt(pc2_neg), new_src)
        if new_src != src:
            write(c, new_src); n_changed += 1

    # --- PCA Visualization 1 prose ---
    elif "Briefly describe the nature of the polarity you see in the first component:" in src:
        new_src = re.sub(
            r"\(positive end: `[^`]*`\)", f"(positive end: {fmt(pc1_pos)})", src, count=1)
        new_src = re.sub(
            r"\(negative end: `[^`]*`\)", f"(negative end: {fmt(pc1_neg)})", new_src, count=1)
        if new_src != src:
            write(c, new_src); n_changed += 1

    # --- PCA Visualization 2 prose ---
    elif "Briefly describe the nature of the polarity you see in the second component:" in src:
        new_src = re.sub(
            r"\(positive end: `[^`]*`\)", f"(positive end: {fmt(pc2_pos)})", src, count=1)
        new_src = re.sub(
            r"\(negative end: `[^`]*`\)", f"(negative end: {fmt(pc2_neg)})", new_src, count=1)
        if new_src != src:
            write(c, new_src); n_changed += 1

    # --- Variance explained table ---
    elif "Variance explained, top 10 PCs (proportion):" in src:
        cum = 0; rows = ["| PC | proportion | cumulative |", "|---:|-----------:|-----------:|"]
        for i in range(min(10, len(COMP))):
            p = float(COMP.iloc[i]["explained_var_ratio"]); cum += p
            rows.append(f"| PC{i+1} | {p*100:.2f}% | {cum*100:.2f}% |")
        new_table = "\n".join(rows)
        new_src = re.sub(
            r"\| PC \| proportion \| cumulative \|[\s\S]+?\| PC10 \|[^\n]*",
            new_table, src, count=1)
        if new_src != src:
            write(c, new_src); n_changed += 1

    # --- Sentiment summary line in the plot section ---
    elif "Per-month mean sentiment" in src and SENT:
        n_with = SENT.get("n_posts_with_sentiment", "?")
        n_total = ING.get("n_posts", "?")
        new_src = re.sub(
            r"\(\d[\d,]* posts of \d[\d,]* total\)",
            f"({n_with:,} posts of {n_total:,} total)", src)
        if new_src != src:
            write(c, new_src); n_changed += 1

    # --- VOCAB top-20 dfidf list ---
    elif "Top 20 significant words in the corpus by DFIDF" in src and ING:
        new_table = "| rank | term |\n|-----:|------|\n" + "\n".join(
            f"| {i+1} | `{t}` |" for i, t in enumerate(ING["top20_dfidf_terms"])
        )
        new_src = re.sub(
            r"\| rank \| term \|[\s\S]+?\| 20 \| `[^`]*` \|",
            new_table, src, count=1)
        if new_src != src:
            write(c, new_src); n_changed += 1

json.dump(nb, open(NB, "w"), indent=1)
print(f"Updated {n_changed} cells in 00_FinalProject.ipynb")

# Print a quick summary of the new LDA topics so you can spot-check
print("\nLDA topics (sorted by mean weight):")
for _, row in TOPIC.head(10).iterrows():
    print(f"  {row['topic_id']}  {row['mean_weight']*100:5.1f}%   {row['top_words']}")

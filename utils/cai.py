import math
import json
import csv
from collections import defaultdict
import re
import os

# ---------------- Genetic tables ----------------
CODON2AA = {
    "UUU":"F","UUC":"F","UUA":"L","UUG":"L","CUU":"L","CUC":"L","CUA":"L","CUG":"L",
    "AUU":"I","AUC":"I","AUA":"I","AUG":"M",
    "GUU":"V","GUC":"V","GUA":"V","GUG":"V",
    "UCU":"S","UCC":"S","UCA":"S","UCG":"S","AGU":"S","AGC":"S",
    "CCU":"P","CCC":"P","CCA":"P","CCG":"P",
    "ACU":"T","ACC":"T","ACA":"T","ACG":"T",
    "GCU":"A","GCC":"A","GCA":"A","GCG":"A",
    "UAU":"Y","UAC":"Y","CAU":"H","CAC":"H","CAA":"Q","CAG":"Q",
    "AAU":"N","AAC":"N","AAA":"K","AAG":"K","GAU":"D","GAC":"D",
    "GAA":"E","GAG":"E","UGU":"C","UGC":"C","UGG":"W",
    "CGU":"R","CGC":"R","CGA":"R","CGG":"R","AGA":"R","AGG":"R",
    "GGU":"G","GGC":"G","GGA":"G","GGG":"G","UAA":"*","UAG":"*","UGA":"*"}

def load_codon_usage(path):
    path=str(path).strip()
    if path.lower().endswith(".json"):
        with open(path,"r",encoding="utf-8") as f: w=json.load(f)
        return {k.upper().replace("T","U"): float(v) for k,v in w.items()}
    rows=[]; header=None
    with open(path,"r",encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row: continue
            if header is None and row[0].lower().startswith("codon"):
                header=[h.strip().lower() for h in row]; continue
            rows.append(row)
    data=[(r[0].strip().upper().replace("T","U"), float(r[1])) for r in rows]
    aa2=defaultdict(list)
    for c,v in data:
        aa=CODON2AA.get(c)
        if aa and aa!="*": aa2[aa].append((c,v))
    w={}
    for aa,lst in aa2.items():
        mx=max(v for _,v in lst) if lst else 1.0
        for c,v in lst: w[c]=(v/mx) if mx>0 else 0.0
    return w

def dna_to_rna(s):  # keep only AUCG
    return re.sub(r"[^AUCG]", "", (s or "").upper().replace("T","U"))

def to_codons(rna):
    L = len(rna) - (len(rna)%3)
    codons = [rna[i:i+3] for i in range(0, L, 3)]
    return [c for c in codons if len(c)==3 and set(c)<=set("AUCG")]

def compute_cai(sequences):
    codons = to_codons(sequences)
    base_path  = "/t9k/mnt/AIM_Project/Cancer_Immune/mRNA_design/codonMamba/benchmark/data/generation"
    codon_usage_table = os.path.join(base_path, "codon_usage_table/human_codon_usage_percent.csv")
    w = load_codon_usage(codon_usage_table)
    ws=[]
    for c in codons:
        aa = CODON2AA.get(c,'?')
        if aa in ('*','?'): continue
        wi=w.get(c)
        if wi is None: continue
        ws.append(max(wi,1e-8))
    return math.exp(sum(math.log(x) for x in ws)/len(ws)) if ws else float("nan")


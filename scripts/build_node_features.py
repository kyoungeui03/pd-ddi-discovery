#!/usr/bin/env python3
"""Experiment D, step 1: text embeddings for the 62,350 non-drug nodes.

WHY THIS EXISTS. Measured in baselines_subgraph.py:178 -- only 10,138 of 79,116 nodes carry a
non-zero feature row, and all 62,350 non-drug nodes are exactly zero. A gene is distinguishable
from another gene only by where it sits in the graph, and the winning checkpoint is epoch 1-2,
so there is no time to learn 62,350 identities from symmetry. This gives them one.

DEPARTURE FROM THE PROPOSAL, and why. The request suggests ESM-2 over UniProt sequences for
genes. gene.parquet has `symbol`, `name`, `biotype` and synonyms but NO sequence, and nothing in
optimuskg maps Ensembl ids to UniProt, so ESM-2 would need a data-sourcing step before it could
run at all. Genes are embedded from `symbol + name + biotype` with the same text encoder as the
ontology types instead. That is weaker than a sequence model -- it cannot see that two unrelated
symbols are structurally similar proteins -- and it is recorded here rather than glossed, so the
comparison is read for what it is. The hook for sequences stays open: drop a {gene_id: sequence}
parquet in and the gene branch can switch.

Text per type, longest-available first:
    gene                         symbol + name + biotype
    disease, phenotype           name + description
    biological_process, cellular_component, molecular_function
                                 name + definition
    pathway                      name
    drug                         NOT touched -- drugs keep their ChemBERTa row

Output follows the ChemBERTa cache schema exactly (ids / emb / has / model / hidden) so the
featurizer can treat the two the same way.

The encoder must be downloaded before this runs on a compute node without internet; pass
--model with a local path in that case.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# node-type file stem -> (parquet stem, fields to concatenate, in order)
TEXT_FIELDS = {
    "gene":                 ("gene", ("symbol", "name", "biotype")),
    "disease":              ("disease", ("name", "description")),
    "phenotype":            ("phenotype", ("name", "description")),
    "pathway":              ("pathway", ("name",)),
    "biological_process":   ("biological_process", ("name", "definition")),
    "cellular_component":   ("cellular_component", ("name", "definition")),
    "molecular_function":   ("molecular_function", ("name", "definition")),
    "anatomy":              ("anatomy", ("name", "definition")),
    "exposure":             ("exposure", ("name", "definition")),
}
DEFAULT_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"


def text_for(props, fields):
    if not hasattr(props, "get"): return ""
    out = []
    for f in fields:
        v = props.get(f)
        if v is None: continue
        if isinstance(v, (list, tuple, np.ndarray)): v = " ".join(str(x) for x in v[:4])
        v = str(v).strip()
        if v and v.lower() not in ("none", "nan"): out.append(v)
    return ". ".join(out)[:512]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes-dir", default=str(ROOT / "optimuskg" / "nodes"))
    ap.add_argument("--out", default=str(ROOT / "optimuskg" / "derived" / "node_text_emb.npz"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: embed only N rows per type")
    a = ap.parse_args(argv)

    ids, texts, kinds = [], [], []
    for kind, (stem, fields) in TEXT_FIELDS.items():
        p = Path(a.nodes_dir) / f"{stem}.parquet"
        if not p.exists():
            print(f"[feat] {kind:<22}(no {stem}.parquet, skipped)"); continue
        d = pd.read_parquet(p)
        if a.limit: d = d.head(a.limit)
        t = [text_for(pr, fields) for pr in d["properties"]]
        n_ok = sum(1 for x in t if x)
        ids += d["id"].astype(str).tolist(); texts += t; kinds += [kind] * len(d)
        print(f"[feat] {kind:<22}{len(d):>7,} rows, {n_ok:>7,} with text "
              f"({100.0*n_ok/max(1,len(d)):.1f}%)  e.g. {next((x for x in t if x), '')[:70]!r}")
    if not ids:
        raise SystemExit("[feat] nothing to embed")

    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[feat] {a.model} on {dev}; {len(ids):,} nodes")
    tok = AutoTokenizer.from_pretrained(a.model)
    mdl = AutoModel.from_pretrained(a.model).to(dev).eval()
    hid = int(mdl.config.hidden_size)
    emb = np.zeros((len(ids), hid), dtype=np.float32)
    has = np.zeros(len(ids), dtype=bool)
    with torch.no_grad():
        for i in range(0, len(ids), a.batch_size):
            chunk = texts[i:i + a.batch_size]
            keep = [j for j, x in enumerate(chunk) if x]
            if not keep: continue
            enc = tok([chunk[j] for j in keep], padding=True, truncation=True,
                      max_length=64, return_tensors="pt").to(dev)
            out = mdl(**enc).last_hidden_state
            # mean over real tokens only; padding would drag short names toward the pad vector
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = ((out * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy().astype(np.float32)
            for r, j in enumerate(keep):
                emb[i + j] = v[r]; has[i + j] = True
            if (i // a.batch_size) % 50 == 0:
                print(f"[feat]   {i + len(chunk):,}/{len(ids):,}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, ids=np.array(ids, dtype=object), emb=emb, has=has,
                        kind=np.array(kinds, dtype=object),
                        model=np.array(a.model), hidden=np.array(hid))
    print(f"[feat] {int(has.sum()):,}/{len(ids):,} embedded, dim {hid} -> {a.out}")
    for k in sorted(set(kinds)):
        sel = np.array([x == k for x in kinds])
        print(f"[feat]   {k:<22}{int(has[sel].sum()):>7,}/{int(sel.sum()):>7,} "
              f"({100.0*has[sel].mean():.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
precompute_chemberta.py — embed every OptimusKG drug's SMILES with a ChemBERTa backbone ONCE
and cache to an .npz (keyed by CHEMBL id, reorderable to any stage0 drug order at load time).
Run once online; the cached featurizer then loads it offline. Missing-SMILES drugs get a zero
row + has=False. Width-agnostic: the cache stores whatever hidden_size the backbone produces
(ChemBERTa-2 77M-MTR = 384, ChemBERTa-v1 = 768).

Run (default = ChemBERTa-2):
  ./.venv/bin/python scripts/precompute_chemberta.py
Legacy v1:
  ./.venv/bin/python scripts/precompute_chemberta.py \
      --model seyonec/ChemBERTa-zinc-base-v1 --out optimuskg/derived/chemberta_raw.npz
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import duckdb
import torch

HOME = Path(__file__).resolve().parent.parent
# Default backbone = ChemBERTa-2 (DeepChem/ChemBERTa-77M-MTR, hidden_size=384). Written to a NEW
# cache file so the v1 cache (chemberta_raw.npz) stays intact for instant rollback.
DEFAULT_MODEL = "DeepChem/ChemBERTa-77M-MTR"
DEFAULT_OUT = HOME / "optimuskg/derived/chemberta2_raw.npz"


def main():
    ap = argparse.ArgumentParser(description="Precompute frozen ChemBERTa drug embeddings")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="HF model id (default DeepChem/ChemBERTa-77M-MTR, 384-d)")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="output .npz cache path")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto = cuda if available. GPU embeds all ~16k drugs in MINUTES; CPU can "
                         "take hours (and blow a 24h SLURM wall). Run this ONCE as its own job.")
    ap.add_argument("--batch-size", dest="bs", type=int, default=64)
    args = ap.parse_args()
    MODEL = args.model
    OUT = Path(args.out)
    con = duckdb.connect(); con.execute("PRAGMA threads=8")
    df = con.execute(
        f"""SELECT id, properties.canonical_smiles AS smiles
            FROM '{(HOME/'optimuskg/nodes/drug.parquet').as_posix()}' ORDER BY id"""
    ).df()
    ids = df["id"].astype(str).tolist()
    smiles = [None if (s is None or s != s or s == "") else str(s)
              for s in df["smiles"].tolist()]
    n = len(ids)
    have = [(i, s) for i, s in enumerate(smiles) if s]
    print(f"drugs={n}  with SMILES={len(have)}  embedding with {MODEL} ...")

    from transformers import AutoTokenizer, AutoModel
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device={dev}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModel.from_pretrained(MODEL).to(dev); mdl.eval()
    H = mdl.config.hidden_size

    emb = np.zeros((n, H), dtype=np.float32)
    has = np.zeros(n, dtype=bool)
    bs = args.bs
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(have), bs):
            chunk = have[s:s + bs]
            idxs = [i for i, _ in chunk]
            smis = [sm for _, sm in chunk]
            enc = tok(smis, return_tensors="pt", padding=True, truncation=True, max_length=256)
            enc = {k: v.to(dev) for k, v in enc.items()}        # move tokens to the model's device
            out = mdl(**enc).last_hidden_state                  # [b,T,H]
            attn = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * attn).sum(1) / attn.sum(1).clamp(min=1)
            emb[idxs] = pooled.cpu().numpy().astype(np.float32)
            for i in idxs:
                has[i] = True
            if (s // bs) % 20 == 0:
                done = s + len(chunk)
                print(f"  {done}/{len(have)}  {done/(time.time()-t0+1e-9):.0f} drug/s")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, ids=np.array(ids, dtype=object), emb=emb, has=has,
                        model=MODEL, hidden=H)
    print(f"wrote {OUT}  emb={emb.shape}  populated={int(has.sum())}  {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

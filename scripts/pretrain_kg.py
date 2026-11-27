#!/usr/bin/env python3
"""Experiment C, step 1: pretrain the PAIR-INDEPENDENT parameters on KG link prediction.

WHICH PARTS, AND WHY -- this is the open question in the request.

SumGNN scores a pair by extracting a subgraph around it, so most of the encoder is defined only
relative to a pair: the qattn query, the DRNL position encoding, the readout. None of that has a
meaning on a lone KG triple and pretraining it would be pretraining a different function.

What IS pair-independent, and what this pretrains:
    node_emb      the per-node embedding table, 79,116 rows -- the thing that is random noise
                  for 62,350 nodes today
    feat_proj     the input projection, or the per-type W_type when experiment D is on
Those are exactly the tensors that form h0 before any subgraph exists, so a value learned here
means the same thing at fine-tune time. Relation-specific propagation weights are deliberately
NOT pretrained: in SumGNN they act inside the subgraph message passing, not on a raw triple.

TASK. DistMult over the support graph: score(h, r, t) = <x_h, w_r, x_t> with
x = node_emb + proj(features). Negatives corrupt the tail with a random node OF THE SAME TYPE,
as requested -- a type-blind corruption makes the task trivial, because telling a gene from a
disease needs no learning.

GRAPH. bundle.graph as the deployed config builds it, which already has no drug-drug edges (DDI
edges are added later by make_split_kgs from the labels, never here) and already has the
shortcut edges dropped. So no DDI or ADE label is touched. Held-out drugs keep their graph
edges, which is the same exposure fine-tuning has and therefore not new leakage.

SELECTION. A random 5% of edges is held out; the epoch with the best validation MRR is saved.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from ddi_pipeline.config import PipelineConfig
from ddi_pipeline.registry import autoload, build_featurizer
from ddi_pipeline.stage0_data import load_stage0
from score_expA import remap_root


class DistMultPretrainer(nn.Module):
    """node_emb + input projection + one vector per relation. Nothing pair-specific."""

    def __init__(self, num_nodes, num_rel, hidden, feat_dim, node_type=None, n_types=0,
                 typed=False):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, hidden)
        nn.init.normal_(self.node_emb.weight, std=0.1)
        self.rel_emb = nn.Embedding(num_rel, hidden)
        nn.init.normal_(self.rel_emb.weight, std=0.1)
        self.typed = typed
        if typed:
            self.type_proj = nn.ModuleList([nn.Linear(feat_dim, hidden) for _ in range(n_types)])
            self.register_buffer("node_type_buf", torch.as_tensor(node_type, dtype=torch.long))
            self.feat_proj = None
        else:
            self.feat_proj = nn.Linear(feat_dim, hidden)
            self.type_proj = None

    def x(self, idx, feat):
        out = self.node_emb(idx)
        if feat is None:
            return out
        f = feat[idx]
        if self.type_proj is None:
            return out + self.feat_proj(f)
        t = self.node_type_buf[idx]
        add = torch.zeros_like(out)
        for ti, proj in enumerate(self.type_proj):
            m = (t == ti)
            if bool(m.any()):
                add[m] = proj(f[m]).to(add.dtype)
        return out + add

    def score(self, h, r, t, feat):
        return (self.x(h, feat) * self.rel_emb(r) * self.x(t, feat)).sum(-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--neg-per-pos", type=int, default=4)
    ap.add_argument("--typed", action="store_true", help="per-type W_type (pair with expD)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-val", type=int, default=5000, help="val edges scored for MRR")
    a = ap.parse_args(argv)

    autoload()
    cfg = PipelineConfig.from_dict(remap_root(json.loads(Path(a.config).read_text())))
    cfg.train.progress = False
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg.device = str(dev)
    bundle = load_stage0(cfg)
    g = bundle.graph
    feat, _ = build_featurizer(cfg)(g)
    feat = feat.to(dev)

    src = g.edge_src.numpy(); dst = g.edge_dst.numpy(); rel = g.edge_rel.numpy()
    nt = g.node_type.numpy()
    n_types = len(g.node_type_names)
    by_type = [np.where(nt == t)[0] for t in range(n_types)]
    print(f"[pre] {len(src):,} edges, {g.num_nodes:,} nodes, {int(g.num_relations)} relations, "
          f"{n_types} node types, feat dim {feat.shape[1]}")

    rng = np.random.default_rng(int(cfg.seed))
    perm = rng.permutation(len(src))
    n_val = max(1, int(len(src) * a.val_frac))
    val_i, tr_i = perm[:n_val], perm[n_val:]
    print(f"[pre] train {len(tr_i):,} / val {len(val_i):,}")

    m = DistMultPretrainer(int(g.num_nodes), int(g.num_relations), int(cfg.hidden),
                           int(feat.shape[1]), node_type=nt, n_types=n_types,
                           typed=bool(a.typed)).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    bce = nn.BCEWithLogitsLoss()

    vs = torch.as_tensor(src[val_i[:a.max_val]], device=dev)
    vr = torch.as_tensor(rel[val_i[:a.max_val]], device=dev)
    vt = torch.as_tensor(dst[val_i[:a.max_val]], device=dev)
    vt_type = nt[dst[val_i[:a.max_val]]]

    def val_mrr(n_cand=50):
        m.eval(); rr = []; hits = 0
        with torch.no_grad():
            pos = m.score(vs, vr, vt, feat)
            for t in range(n_types):
                sel = np.where(vt_type == t)[0]
                if len(sel) == 0 or len(by_type[t]) < 2: continue
                cand = torch.as_tensor(
                    rng.choice(by_type[t], size=(len(sel), n_cand)), device=dev)
                s = torch.as_tensor(sel, device=dev)
                neg = m.score(vs[s].unsqueeze(1).expand(-1, n_cand),
                              vr[s].unsqueeze(1).expand(-1, n_cand), cand, feat)
                rank = 1 + (neg > pos[s].unsqueeze(1)).sum(1)
                rr.append((1.0 / rank.float()).cpu().numpy())
                hits += int((rank <= 10).sum())
        m.train()
        if not rr: return 0.0, 0.0
        allrr = np.concatenate(rr)
        return float(allrr.mean()), hits / max(1, len(allrr))

    best, best_state, hist = -1.0, None, []
    for ep in range(a.epochs):
        t0 = time.time(); order = rng.permutation(len(tr_i)); tot = 0.0; nb = 0
        for b in range(0, len(order), a.batch_size):
            e = tr_i[order[b:b + a.batch_size]]
            h = torch.as_tensor(src[e], device=dev); r = torch.as_tensor(rel[e], device=dev)
            t = torch.as_tensor(dst[e], device=dev)
            # same-TYPE tail corruption
            tt = nt[dst[e]]
            neg_t = np.empty((len(e), a.neg_per_pos), dtype=np.int64)
            for ty in np.unique(tt):
                sel = np.where(tt == ty)[0]
                pool = by_type[ty] if len(by_type[ty]) else np.arange(g.num_nodes)
                neg_t[sel] = rng.choice(pool, size=(len(sel), a.neg_per_pos))
            ntt = torch.as_tensor(neg_t, device=dev)
            ps = m.score(h, r, t, feat)
            ns = m.score(h.unsqueeze(1).expand(-1, a.neg_per_pos),
                         r.unsqueeze(1).expand(-1, a.neg_per_pos), ntt, feat)
            loss = bce(ps, torch.ones_like(ps)) + bce(ns, torch.zeros_like(ns))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); nb += 1
        mrr, h10 = val_mrr()
        hist.append(dict(epoch=ep, loss=tot / max(1, nb), val_mrr=mrr, val_hits10=h10))
        star = ""
        if mrr > best:
            best, star = mrr, "  *"
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        print(f"[pre] epoch {ep:>2}  loss {tot/max(1,nb):.4f}  val MRR {mrr:.4f}  "
              f"Hits@10 {h10:.4f}  {time.time()-t0:.0f}s{star}", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "best_val_mrr": best, "history": hist,
                "typed": bool(a.typed), "hidden": int(cfg.hidden),
                "feat_dim": int(feat.shape[1]), "num_nodes": int(g.num_nodes),
                "split_kind": cfg.split_kind, "seed": int(cfg.seed),
                "featurizer": cfg.featurizer}, a.out)
    print(f"[pre] best val MRR {best:.4f} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

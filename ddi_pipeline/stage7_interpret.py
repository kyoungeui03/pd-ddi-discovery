"""
stage7_interpret.py — PATH INTERPRETATION (EmerGNN's signature interpretability).

Faithful port of models.py visualize_forward/visualize + base_model.visualize, in pure
torch (no torchdrug variadic_topk). For a (drugA, drugB) query, EmerGNN's prediction is
explained by the highest-attention biological PATHS between them: edges are weighted by
the per-layer, query-conditioned relation attention, and a beam search returns the top
head->tail paths. Each discovered DDI+ADE candidate thus comes with a mechanistic
explanation, e.g.  DRUG_A --(targets)--> hERG <--(targets)-- DRUG_B.

We run the beam search on the per-query L-hop subgraph extracted under the ENCODER'S OWN caps
(fanout / max_nodes), so the explanation ball is the same truncation regime as the scoring ball.

HONEST SCOPE (audit-r7) -- what this is NOT:
  * NOT bit-identical to the scored subgraph. The encoder seeds its sampler with the batch segment
    offset, not the pair, so the node set is a RESAMPLE of the same regime, not the same draw.
  * NOT gene-level attribution. Path score = sum of the query-conditioned RELATION weights
    (score(path) = sum_l w[l][r_l]); it contains no per-NODE term, so two node-disjoint routes with
    the same relation sequence tie EXACTLY and the winner is decided by edge storage order. Report
    the relation SEQUENCE as the mechanism claim; treat the named genes as one witness among ties.
  * NOT axis-specific. The search reads only (head, tail); the per-axis decoder head is never
    consulted, so a path explains the PAIR, not the (pair, ADE-axis) triple.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from .propagation_kg import extract_batch_subgraph


def _rel_name(rel_id: int, all_rel_prop: int, idd_rel: int, base_names: list) -> str:
    nb = (all_rel_prop - 2) // 2          # rel 0=DDI, [1..nb]=fwd, [nb+1..2nb]=inv, last=idd
    if rel_id == 0:
        return "DDI"
    if rel_id == idd_rel:
        return "self"
    if 1 <= rel_id <= nb:
        return base_names[rel_id - 1]
    return base_names[rel_id - 1 - nb] + "_inv"


def beam_search_paths(kg, src: int, dst: int, layer_w: torch.Tensor, L: int,
                      beam: int = 5, max_paths: int = 3) -> List[Tuple[float, list]]:
    """Top head->tail paths (length <= L) by summed relation-attention weight.
    kg: a (local) Propagation/SubgraphPropagationKG; src/dst are its node ids;
    layer_w: [L, all_rel_prop]. Returns [(score, [(u,rel,v),...]), ...] best-first.
    idd self-loops let a node 'wait', so length<L paths are captured at earlier layers."""
    es = kg.edge_src.tolist(); ed = kg.edge_dst.tolist(); er = kg.edge_rel.tolist()
    lw = [layer_w[l].tolist() for l in range(L)]
    # adjacency by source node
    from collections import defaultdict
    out_edges = defaultdict(list)
    for e in range(len(es)):
        out_edges[es[e]].append((ed[e], er[e]))
    # SIMPLE-PATH + TAIL-MASK guards (audit-r7). Without them the search returns non-simple walks:
    # measured 10/24 emitted paths revisited a node, and the #1 candidate's headline "4-hop
    # convergence" was a shared-target 2-hop with an out-and-back bounce (A->g1->g2->g1->B). The
    # un-normalized sum also PREFERS that shape, because every extra hop adds a positive relation
    # weight (probe: a padded 4-hop detour scored 3.6000 vs the direct 1-hop at 1.0500). The
    # reference implementation masks edges INTO the tail mid-path (models.py:140) and normalizes by
    # length (models.py:212); both were missing from this port.
    #   - visited set: a mechanism path must not revisit a node (idd self-loops are the legitimate
    #     "wait" and are exempt -- they are how a length<L path is expressed at depth L).
    #   - tail mask: the tail may only be entered on the FINAL step, so the tail is not used as an
    #     intermediate relay.
    beams = {src: [(0.0, (), frozenset((src,)))]}  # node -> list of (score, path tuple, visited)
    reached: List[Tuple[float, tuple]] = []
    for l in range(L):
        new = defaultdict(list)
        w = lw[l]
        last_layer = (l == L - 1)
        for u, cand in beams.items():
            for (v, r) in out_edges.get(u, ()):
                is_idd = (r == kg.idd_rel)
                # the tail is a legal destination only on the final step (or via an idd wait once
                # already there); entering it earlier would relay THROUGH the query endpoint.
                if v == dst and not last_layer and not is_idd:
                    continue
                ew = w[r]
                for (sc, path, vis) in cand:
                    if not is_idd and v in vis and v != dst:
                        continue                    # revisit -> not a simple path
                    new[v].append((sc + ew, path + ((u, r, v),),
                                   vis if is_idd else (vis | {v})))
        for v in new:
            new[v].sort(key=lambda x: -x[0])
            new[v] = new[v][:beam]
        beams = new
        for (sc, path, _vis) in beams.get(dst, ()):   # tail reached at this depth
            reached.append((sc, path))
    # LENGTH-NORMALIZED ranking: score by mean relation weight over the REAL (non-idd) hops, so a
    # path is not rewarded for padding itself with self-loops. Ties fall back to the raw sum.
    def _norm(item):
        sc, path = item
        nh = sum(1 for (_u, r, _v) in path if r != kg.idd_rel)
        return (sc / nh if nh else 0.0, sc)
    reached.sort(key=lambda x: (-_norm(x)[0], -_norm(x)[1]))
    # dedup identical (non-self) edge sequences, keep best
    seen, out = set(), []
    for sc, path in reached:
        core = tuple((u, r, v) for (u, r, v) in path if r != kg.idd_rel)
        key = core
        if key in seen:
            continue
        seen.add(key)
        out.append((sc, list(path)))
        if len(out) >= max_paths:
            break
    return out


def explain_pair(encoder, kg, bundle, node_feat, head: int, tail: int, *,
                 n_layers: int, num_beam: int = 5, max_paths: int = 3,
                 axis: Optional[int] = None) -> List[dict]:
    """Return up to max_paths human-readable reasoning paths for the (head,tail) query.

    `axis` (E1): with an axis-conditioned encoder the relation attention -- and hence the beam
    search that ranks paths -- depends on WHICH ADE is being explained, so the same pair yields a
    DIFFERENT path for hyperkalemia than for bleeding. Without it (faithful EmerGNN) the attention
    is a function of the drug pair alone and every axis gets a byte-identical path,
    which is why an explanation had to be reported as 'why these two drugs interact', never 'why
    they cause THIS ADE'.
    Each: {'score', 'hops', 'path_str'} where hops is [(node_name, rel_name, node_name)]
    with idd self-loops dropped for readability."""
    # Explain on the SAME truncation regime the scorer used. Previously this passed fanout_cap=None /
    # max_nodes=None, i.e. an UNCAPPED L-hop BFS: measured on the real gen-config graph that is
    # 89,342 nodes / 22,981,804 edges = 99.94% of the KG and 147x the scorer's 1,200-node /
    # 156,268-edge receptive field, so the "explanation" was computed on a graph the model never saw
    # -- and the layer-3/4 beam expansion over ~23M edges is what makes the gen job run out of memory.
    # Inheriting the encoder's own caps makes the explanation ball the same REGIME as the scoring ball.
    # It is still not bit-identical: the encoder seeds its sampler with the batch segment offset
    # (stage2_encoder.py:177 seed=s), not the pair, so the exact node set is a resample. Say
    # "a resample of the scoring regime", never "exactly the paths that drive the score" (audit-r7).
    ls = extract_batch_subgraph(kg, torch.tensor([head]), torch.tensor([tail]), n_layers,
                                fanout_cap=getattr(encoder, "subgraph_fanout", None),
                                max_nodes=getattr(encoder, "subgraph_max_nodes", None))
    if axis is not None and bool(getattr(encoder, "axis_conditioned", False)):
        lw = encoder.query_relation_weights(head, tail, node_feat, axis=int(axis))   # [L, R]
    else:
        lw = encoder.query_relation_weights(head, tail, node_feat)                   # [L, R]
    s, d = int(ls.local_heads[0]), int(ls.local_tails[0])
    paths = beam_search_paths(ls.kg, s, d, lw, n_layers, beam=num_beam, max_paths=max_paths)
    g = bundle.graph
    base = g.relation_vocab.base_names

    def nname(local_idx: int) -> str:
        gi = int(ls.global_nodes[local_idx])
        if gi < g.num_drugs:
            return g.drug_names[gi] or g.index_to_id[gi]
        return g.index_to_id[gi]

    out = []
    for sc, path in paths:
        hops = [(nname(u), _rel_name(r, ls.kg.all_rel_prop, ls.kg.idd_rel, base), nname(v))
                for (u, r, v) in path if r != ls.kg.idd_rel]
        if not hops:
            continue
        seq = hops[0][0]
        for (_, rel, v) in hops:
            seq += f" --[{rel}]--> {v}"
        # `hops` (the node/relation triples) is returned too, not just the rendered string: the
        # downstream shape classifier needs the node sequence, and re-parsing path_str would be
        # brittle (drug names can contain the arrow glyphs).
        out.append({"score": round(float(sc), 4), "n_hops": len(hops), "path_str": seq,
                    "hops": hops})
    return out


def _path_shape(hops) -> str:
    """Coarse label for what the path actually looks like, so a reader can filter on shape instead
    of eyeballing strings: 'DGGD' (drug-gene-gene-drug convergence, the motif L=4 exists for),
    'DGD' (shared target), 'non_simple' (revisits a node -- should not occur post-audit-r7),
    'other' (routes through a non-gene node), '' (no path)."""
    if not hops:
        return ""
    nodes = [hops[0][0]] + [h[2] for h in hops]
    if len(set(nodes)) != len(nodes):
        return "non_simple"
    interior = nodes[1:-1]
    if not interior:
        return "direct"
    if all(str(n).startswith("ENSG") for n in interior):
        return f"DG{'G' * (len(interior) - 1)}D"
    return "other"


def explain_candidates(encoder, kg, bundle, node_feat, df, *, n_layers: int,
                       top_n: Optional[int] = None, num_beam: int = 5, progress_every: int = 200):
    """Attach the mechanism explanation to a stage6 candidate df.

    Emits FOUR columns, not one (audit-r7 C4):
      top_path    human-readable path string ('' when no path was found)
      path_score  the beam-search score -- length-normalized mean relation-attention weight
      n_hops      number of REAL (non-idd) hops
      path_shape  see _path_shape

    Previously only `top_path` survived: `score` and `n_hops` were computed and thrown away, which
    made the framework's E3b test ("does path score predict EHR confirmation?") uncomputable from
    any artifact the pipeline emits. They are cheap to keep and are the only quantitative evidence
    the G3 claim has.

    top_n=None (the new default) explains the WHOLE frame. The old default silently truncated to
    the first `top_n` rows AND returned only those rows, so the caller's frame was replaced by a
    head() slice -- which is how the explained file ended up disjoint from the final candidate list.
    Now the full frame is always returned; a non-None top_n explains only the first top_n rows but
    still returns every row (unexplained rows carry '' / NaN), so no candidate is ever dropped here.
    """
    out = df.copy()
    n = len(out) if top_n is None else min(int(top_n), len(out))
    # axis name -> index, only when the encoder actually consumes it (E1)
    _ax_index = None
    if bool(getattr(encoder, "axis_conditioned", False)):
        _names = list(getattr(bundle.labels, "axis_names", []) or [])
        _ax_index = {str(nm): i for i, nm in enumerate(_names)}
    paths, scores, hops_n, shapes = [], [], [], []
    for i, (_, row) in enumerate(out.iterrows()):
        if i >= n:
            paths.append(""); scores.append(float("nan")); hops_n.append(-1); shapes.append("")
            continue
        if progress_every and i and i % progress_every == 0:
            print(f"[explain] {i}/{n}", flush=True)
        a = bundle.graph.id_to_index[row["drug_a"]]
        b = bundle.graph.id_to_index[row["drug_b"]]
        # E1: explain THIS row's ADE, not just "this pair". _ax_index is None for a faithful
        # encoder, which reproduces the previous behaviour exactly.
        ax_i = _ax_index.get(str(row.get("ade_axis", ""))) if _ax_index else None
        ex = explain_pair(encoder, kg, bundle, node_feat, a, b,
                          n_layers=n_layers, num_beam=num_beam, max_paths=1, axis=ax_i)
        if ex:
            e = ex[0]
            paths.append(e["path_str"]); scores.append(float(e["score"]))
            hops_n.append(int(e["n_hops"])); shapes.append(_path_shape(e.get("hops")))
        else:
            paths.append(""); scores.append(float("nan")); hops_n.append(0); shapes.append("")
    out["top_path"] = paths
    out["path_score"] = scores
    out["n_hops"] = hops_n
    out["path_shape"] = shapes
    return out


def _selftest() -> None:
    import numpy as np
    from .config import PipelineConfig
    from .stage0_data import load_stage0
    from .stage1_split import make_splitter
    from .propagation_kg import make_split_kgs, rel_layout, build_serve_kg
    from .registry import autoload, build_featurizer, build_encoder, build_decoder
    autoload()
    cfg = PipelineConfig.smoke_config(split_kind="s1", decoder="linear")
    bundle = load_stage0(cfg)
    arp = rel_layout(bundle.graph.relation_vocab.num_base)["all_rel_prop"]
    rng = np.random.default_rng(0)
    split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, rng)
    train_kg, *_ = make_split_kgs(bundle.graph, bundle.labels, split, "S1", rng)
    feat = build_featurizer(cfg); enc = build_encoder(cfg, bundle.graph)
    dec = build_decoder(cfg, in_dim=enc.out_dim)
    nf, _ = feat(bundle.graph)
    P = bundle.labels.pairs
    a, b = int(P[0, 0]), int(P[0, 1])
    serve = build_serve_kg(bundle.graph, bundle.known_pairs)
    ex = explain_pair(enc, serve, bundle, nf, a, b, n_layers=cfg.n_layers, num_beam=5, max_paths=3)
    assert isinstance(ex, list)
    for e in ex:
        assert "path_str" in e and e["n_hops"] >= 1 and np.isfinite(e["score"])
    print(f"[stage7] OK path interpretation: {len(ex)} explanatory path(s) for a sample pair")
    for e in ex[:3]:
        print(f"   ({e['score']}, {e['n_hops']} hops) {e['path_str']}")


if __name__ == "__main__":
    _selftest()

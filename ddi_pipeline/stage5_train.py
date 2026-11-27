"""
stage5_train.py — LOSS + TRAINING loop (faithful EmerGNN protocol + extensions).

Losses:
  - faithful_bce : GT base_model.train — flatten p_scores[p_y>0] and n_scores[paired
    p_y>0], plain BCE vs ones/zeros (axis-matched paired corrupted negative).
  - ml_bce / nnpu: masked per-axis PU extensions (kept for ablation).

Trainer (faithful path): per-epoch fact/query KG rebuild (cached biomed+idd skeleton),
1 paired corrupted negative per positive, eval via eval_suite (val signal = macro
per-axis AUPR), ReduceLROnPlateau(mode='max'), checkpoint best.pt + checkpoint.pt,
JSONL metric logging, resume. ALL encoders (emergnn + baselines) train with the SAME
protocol/eval KG/paired negatives for a fair comparison.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

# How often the non-tty progress logger prints one line. 120s keeps a multi-hour epoch visible in
# the SLURM .out without flooding it (a full-scale epoch is ~78,600 steps).
PROGRESS_EVERY_S = 120.0

import math

import numpy as np
import torch
import torch.nn.functional as F

from .propagation_kg import build_skeleton, make_split_kgs, rebuild_train_kg, rel_layout
from .stage1_split import NegativeSampler, build_eval_pairs, eval_neg_rng, EVAL_MONITOR_SEED
from .stage3_fusion import FusedEncoder, build_fusion, supcon_loss
from .eval_suite import eval_split
from . import distributed as ddp
from .checkpoint import (save_checkpoint, load_checkpoint, restore_into,
                         load_training_state, JsonlLogger)


def _make_bar(iterable=None, *, total=None, desc="", leave=True, enabled=True):
    """tqdm progress bar when enabled AND stderr is a tty AND tqdm is importable;
    otherwise a no-op passthrough (iterate the iterable, ignore .update/.set_postfix)."""
    if enabled and sys.stderr.isatty():
        try:
            from tqdm import tqdm
            return tqdm(iterable, total=total, desc=desc, leave=leave,
                        dynamic_ncols=True, file=sys.stderr)
        except Exception:
            pass

    # NOT a tty (i.e. a SLURM batch job): tqdm would emit nothing, so a long epoch looked completely
    # frozen -- a real full-scale epoch is 78,613 steps and took >4h with ZERO output, which is
    # indistinguishable from a hang and forced a py-spy attach just to confirm the job was alive.
    # Emit a plain periodic line instead: same information, one line every PROGRESS_EVERY_S seconds,
    # flushed so it lands in the .out file immediately.
    class _Log:
        def __init__(self, it, total, desc):
            self._quiet = not ddp.is_main()   # every rank runs the same step count; one voice is enough
            self._it = it if it is not None else range(0)
            self._total = total if total is not None else (len(it) if hasattr(it, "__len__") else None)
            self._desc = desc or "progress"
            self._n = 0
            self._t0 = self._last = time.time()
            self._post = ""
        def __iter__(self): return iter(self._it)
        def update(self, k=1, *a, **kw):
            self._n += int(k)
            if self._quiet:
                return
            now = time.time()
            if now - self._last < PROGRESS_EVERY_S:
                return
            self._last = now
            el = now - self._t0
            rate = self._n / el if el > 0 else 0.0
            if self._total:
                pct = 100.0 * self._n / self._total
                eta = (self._total - self._n) / rate if rate > 0 else float("nan")
                print(f"[{self._desc}] {self._n:,}/{self._total:,} ({pct:.1f}%) "
                      f"{rate:.1f} it/s  elapsed {el/60:.0f}m  ETA {eta/60:.0f}m  {self._post}",
                      flush=True)
            else:
                print(f"[{self._desc}] {self._n:,}  {rate:.1f} it/s  elapsed {el/60:.0f}m  {self._post}",
                      flush=True)
        def set_postfix(self, *a, **kw):
            self._post = " ".join(f"{k}={v}" for k, v in kw.items())
        def close(self): pass
    return _Log(iterable, total, desc)

_SCHEME = {"random": "S0", "s1": "S1", "s2": "S2", "temporal": "S0"}


class WeightEMA:
    """Exponential moving average of the model weights, EVALUATED AND SAVED (never one or the
    other -- reporting an EMA number while writing raw weights would make best.pt a model that was
    never measured).

    decay ramps as min(decay, (1+t)/(10+t)): a fixed 0.999 from step 0 would hold the average near
    the RANDOM initialisation for the first few thousand steps and drag the model backwards.
    Updated after opt.step(), where every DDP rank already holds identical weights, so the average
    is identical on every rank without any extra communication."""

    def __init__(self, params, decay: float):
        self.decay = float(decay)
        self.t = 0
        self.shadow = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self, params) -> None:
        self.t += 1
        d = min(self.decay, (1.0 + self.t) / (10.0 + self.t))
        for sh, p in zip(self.shadow, params):
            sh.mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def swap_in(self, params):
        backup = [p.detach().clone() for p in params]
        for p, sh in zip(params, self.shadow):
            p.data.copy_(sh)
        return backup

    @torch.no_grad()
    def swap_out(self, params, backup) -> None:
        for p, b in zip(params, backup):
            p.data.copy_(b)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "t": self.t, "shadow": self.shadow}

    def load_state_dict(self, sd: dict) -> None:
        self.decay = float(sd["decay"]); self.t = int(sd["t"])
        for sh, v in zip(self.shadow, sd["shadow"]):
            sh.copy_(v)


def faithful_bce_loss(p_logits, p_y, n_logits, n_axis_sel, adv_temp: float = 0.0,
                      pos_w=None):
    """GT loss: BCE over positives (p_y>0)=1 and axis-matched negatives (n_axis_sel>0)=0.

    adv_temp>0 == SELF-ADVERSARIAL negative weighting (RotatE, Sun et al. ICLR 2019): weight each
    negative by softmax(adv_temp * neg_logit) (DETACHED), so the HARDEST negatives -- the high-logit
    false positives the model is over-confident about -- dominate the gradient. This is the fix for
    per-axis logit SATURATION: plain BCE plateaus (grad~0) once scores are high, giving no pressure to
    separate near-tied within-axis candidates; the adversarial weight re-injects gradient exactly on
    the ties. adv_temp=0 recovers the plain (balanced) BCE."""
    pos_l = p_logits[p_y > 0]
    neg_l = n_logits[n_axis_sel > 0]
    if pos_l.numel() == 0 and neg_l.numel() == 0:
        return p_logits.sum() * 0.0
    if pos_l.numel():
        # softplus(-x) == -log(sigmoid(x)) EXACTLY, but without the clamp. See the neg_bce comment
        # below: the clamped form silently zeroes the gradient past |logit| ~= 16.1.
        pos_bce = F.softplus(-pos_l)
        if pos_w is None:
            pos_loss = pos_bce.mean()
        else:
            # pos_w is [rows, axes] like p_y and is masked with the SAME boolean, so weights and
            # logits stay aligned cell-for-cell. Normalising by sum(w) rather than count keeps the
            # loss on the same scale as the unweighted mean, so the LR does not have to be retuned
            # when the weights change -- and w == 1 everywhere reproduces .mean() exactly.
            w = pos_w[p_y > 0]
            pos_loss = (w * pos_bce).sum() / w.sum().clamp(min=1e-8)
    else:
        pos_loss = pos_l.sum() * 0.0
    if neg_l.numel():
        # THE CLAMP WAS A GRADIENT KILLER (measured 2026-08-09, ourmodel_random_v2_v3).
        # -log((1 - sigmoid(x)).clamp(1e-7, ...)) saturates at x = log((1-1e-7)/1e-7) = 16.118, and
        # clamp() has ZERO gradient outside its range. So any negative whose logit passed 16.118
        # stopped pushing back -- while the positive term kept pushing every logit up. adv_temp
        # makes this fatal rather than merely sloppy: softmax(adv_temp * neg_logit) concentrates
        # essentially ALL the negative weight on the HIGHEST-logit negatives, i.e. exactly the ones
        # that had already crossed 16.118 and gone silent. The negative term became a constant
        # 16.118 with no gradient at all, so nothing could pull the logits back.
        # Observed: loss 0.63 -> 15.16 inside one epoch, then pinned at ~17.7 = 16.118 (clamped
        # negative BCE) + ~1.6 (interaction term), val_aupr 0.5114, f1_macro 0.6667 (== predict
        # every pair positive), kappa 0.0005. grad_clip=1.0 was ACTIVE and did not help, because
        # this is a sustained drift in a consistent direction, not a single exploding step.
        # softplus(x) == -log(1 - sigmoid(x)) exactly, is unbounded, and its gradient is
        # sigmoid(x) -> 1, so the hardest negative always keeps a full-strength restoring force.
        # fullneg survived 19 epochs on the clamped form only because adv_temp=0 there averages
        # over ALL negatives, so the un-saturated majority kept supplying gradient.
        neg_bce = F.softplus(neg_l)
        if adv_temp > 0.0:
            w = torch.softmax(adv_temp * neg_l.detach(), dim=0)   # hardest negatives dominate
            neg_loss = (w * neg_bce).sum()
        else:
            neg_loss = neg_bce.mean()
    else:
        neg_loss = neg_l.sum() * 0.0
    return pos_loss + neg_loss


def ml_bce_loss(logits, y, label_mask, pos_weight=None):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    return (bce * label_mask).sum() / label_mask.sum().clamp(min=1.0)


def nnpu_loss(logits, y, label_mask, is_pos, pi: float = 1e-3, beta: float = 0.0):
    m = label_mask.bool()
    if m.sum() == 0:
        return logits.sum() * 0.0
    lg = logits[m]; yy = y[m]; pos = yy > 0; unl = ~pos
    sp_pos = F.softplus(-lg); sp_neg = F.softplus(lg)
    n_p = pos.sum().clamp(min=1); n_u = unl.sum().clamp(min=1)
    r_p_plus = sp_pos[pos].sum() / n_p
    r_p_minus = sp_neg[pos].sum() / n_p
    r_u_minus = sp_neg[unl].sum() / n_u
    neg_risk = r_u_minus - pi * r_p_minus
    if float(neg_risk.detach()) < -beta:
        return pi * r_p_minus - beta
    return pi * r_p_plus + neg_risk


class Trainer:
    def __init__(self, config, encoder, decoder, featurizer, bundle, *, all_rel_prop: int):
        self.config = config
        # optional Transformer readout + CL head (all OFF => faithful path unchanged). Wrap the
        # encoder ONCE so the readout is inside every encode_pairs (train/eval/inference identical);
        # if the caller already passed a FusedEncoder (inference restore path), don't double-wrap.
        transformer, cl_head = build_fusion(config, int(encoder.out_dim))
        if transformer is not None and not isinstance(encoder, FusedEncoder):
            encoder = FusedEncoder(encoder, transformer)
        self.cl_head = cl_head
        self.encoder = encoder
        self.decoder = decoder
        self.featurizer = featurizer
        self.bundle = bundle
        self.all_rel_prop = all_rel_prop
        self.scheme = _SCHEME.get(config.split_kind, "S0")
        from .utils import resolve_device
        self.device = resolve_device(config.device)
        # ---- bf16 CAPABILITY GATE ---------------------------------------------------------------
        # _faithful_epoch runs torch.autocast(dtype=torch.bfloat16, enabled=config.train.amp) and
        # gates that ONLY on device.type in ("cuda","cpu") -- it never asks whether the card can do
        # bf16. Volta (V100, sm_70) and Pascal (P100, sm_60) cannot: the op either falls back to a
        # DIFFERENT numeric path or dies in a kernel. Either way the run is no longer comparable to
        # the Ampere+ runs every published number here came from, and it would fail SILENTLY.
        # Fail here instead -- before a GPU-day is spent -- and name the two ways out.
        if bool(getattr(config.train, "amp", False)) and self.device.type == "cuda":
            try:
                _bf16_ok = bool(torch.cuda.is_bf16_supported())
            except Exception:
                _bf16_ok = False
            if not _bf16_ok:
                _nm = torch.cuda.get_device_name(self.device) if torch.cuda.is_available() else "?"
                raise RuntimeError(
                    f"train.amp is on but this GPU ({_nm}) has no native bf16. Running anyway would "
                    f"silently use a different numeric path than every Ampere+ result on record. "
                    f"Either submit with AMP=0 (fp32 everywhere -- device-independent, and this "
                    f"workload is launch-bound at ~26% GPU utilisation so amp buys almost nothing), "
                    f"or keep the bf16-only --constraint.")
        encoder.to(self.device); decoder.to(self.device); featurizer.to(self.device)
        if self.cl_head is not None:
            self.cl_head.to(self.device)
        with torch.no_grad():
            feat, _ = featurizer(bundle.graph)
        self.node_feat = feat.detach().to(self.device)
        params = list(encoder.parameters()) + list(decoder.parameters()) + list(featurizer.parameters())
        if self.cl_head is not None:
            params += list(self.cl_head.parameters())
        self.opt = torch.optim.Adam(params, lr=config.train.lr,
                                    weight_decay=config.train.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, mode="max")
        # cosine is installed in fit(), where steps-per-epoch is finally known. Until then the
        # plateau object above stands in so anything that touches self.scheduler still works.
        self._sched_per_step = False
        # Emergent re-weighting reads a single-drug ADE reference (SIDER / OnSIDES / union), which
        # is TRAINING-time data; it never touches val/test.
        self.slice_oracle = None
        # ALSO built for the additive decoder: its s_A/s_B heads are identified by the same
        # single-drug reference, masked to covered drugs.
        _need_oracle = (bool(getattr(config.train, "slice_weighting", False))
                        or bool(getattr(config, "sumgnn_solo_head", False)))
        if _need_oracle:
            from .slices import SliceOracle
            _src = str(getattr(config.train, "slice_source", "sider"))
            self.slice_oracle = SliceOracle.from_parquet(bundle, _src)
            if ddp.is_main():
                _cov = int(self.slice_oracle.cov.sum())
                _why = ("slice weighting" if bool(getattr(config.train, "slice_weighting", False))
                        else "additive solo head")
                print(f"[train] {_why}: single-drug reference source={_src} "
                      f"covered={_cov}/{self.slice_oracle.n_drugs} drugs "
                      f"emergent={config.train.emergent_weight} "
                      f"obvious={config.train.obvious_weight} "
                      f"obvious_partial={'(=obvious)' if float(getattr(config.train, 'obvious_partial_weight', -1.0)) < 0 else config.train.obvious_partial_weight}",
                      flush=True)
        self.skeleton = build_skeleton(bundle.graph)
        # EXACTLY the optimizer's parameter list: the same tensors are all-reduced, clipped and
        # stepped, so none of the three can drift from the others. The old clip list omitted the
        # featurizer; that was harmless in practice (both shipped featurizers -- chemberta_cached
        # and offline_hash -- have ZERO parameters, verified), so unifying the lists does NOT
        # change the single-GPU numbers. It removes a trap for a future trainable featurizer.
        self._ddp_params = params
        # EMA over exactly the parameters the optimizer updates, so shadow and live stay aligned.
        # MUST come after _ddp_params exists -- it is built from that exact list.
        _ed = float(getattr(config.train, "ema_decay", 0.0) or 0.0)
        self.ema = WeightEMA(self._ddp_params, _ed) if _ed > 0.0 else None
        # Every rank must start from identical weights, or averaging their gradients is
        # meaningless. Broadcast rank 0's parameters once, here, after construction.
        ddp.sync_params_([encoder, decoder, featurizer, self.cl_head])

    # ---- one faithful epoch ----
    def _faithful_epoch(self, split, train_kg, sampler, rng, *, epoch=0, total=0) -> float:
        n_skipped = 0
        self.encoder.train(); self.decoder.train()
        if self.cl_head is not None:
            self.cl_head.train()
        cl_w = float(getattr(self.config.fusion, "cl_weight", 0.0)) if self.cl_head is not None else 0.0
        # Every rank permutes with the SAME rng state, so they see one common shuffle and then
        # take disjoint equal-sized strides of it -- no pair is processed twice in an epoch and
        # every rank runs the identical number of steps (see distributed.shard_rows).
        rows = ddp.shard_rows(rng.permutation(np.asarray(self._query_rows)))
        # SEPARATE per-rank stream for everything drawn PER BATCH (corrupted negatives, InfoNCE
        # partners). `rng` itself must stay bit-identical across ranks -- it drives this epoch's
        # shuffle and the per-epoch fact/query KG rebuild, and both draw a FIXED number of values,
        # so they stay in lockstep. Negative sampling does not: sample_corrupted REJECTS known
        # pairs and self-pairs, so its draw count depends on the batch, and since each rank holds a
        # different batch the shared stream would desynchronize after the first step -- from then on
        # the ranks would shuffle differently and rebuild DIFFERENT training KGs, i.e. average
        # gradients taken on different graphs. Seeded by (seed, epoch, rank): deterministic, and
        # identical whether epoch N is reached in one run or after a resume.
        # world_size==1 keeps `rng` itself, so the single-GPU path is bit-identical to before DDP.
        brng = (rng if ddp.get_world_size() <= 1
                else np.random.default_rng([int(self.config.seed), int(epoch), ddp.get_rank()]))
        bs = max(2, self.config.train.batch_queries)
        # bf16 autocast (config.train.amp): forward+loss only; backward/opt.step stay fp32. bf16 needs
        # NO GradScaler. Guarded to cuda/cpu (mps autocast coverage is partial). The rspmm SUM reduction
        # is forced fp32 inside generalized_rspmm, so hub accumulation keeps precision under --no-deg-norm.
        amp_on = bool(getattr(self.config.train, "amp", False)) and self.device.type in ("cuda", "cpu")
        _adt = self.device.type if self.device.type in ("cuda", "cpu") else "cpu"
        losses = []
        starts = list(range(0, len(rows), bs))
        bar = _make_bar(total=len(starts), desc=f"epoch {epoch + 1}/{total}",
                        leave=False, enabled=self._use_bar)
        _set_seed = getattr(self.encoder, "set_sample_seed", None)
        _rank = ddp.get_rank()
        # E1 off -> every call below is byte-identical to the faithful path.
        _axis_cond = bool(getattr(self.encoder, "axis_conditioned", False))
        for _si, s in enumerate(starts):
            batch = rows[s:s + bs]
            # RESAMPLE the subgraph fanout every step. Without this the sampler ran from a fixed
            # generator state on every batch of every epoch, so each hub kept ONE frozen 5% slice
            # of its neighbourhood for the entire run (see EmerGNNEncoder.set_sample_seed).
            # Deterministic in (epoch, step, rank) -> a resumed run reproduces the uninterrupted
            # one, and DDP ranks (which hold different batches) draw independently.
            if _set_seed is not None:
                _set_seed(((int(epoch) * 10_000_003 + _si) * 8 + _rank) & 0x7FFFFFFF)
            if hasattr(self.encoder, "reset_pass_cache"):
                self.encoder.reset_pass_cache()   # new optimizer step -> invalidate any memoized pair-
                #                                   independent pass (params change); shared within the step
            ph, pt, pos_y, nh, nt = build_eval_pairs(self.bundle.labels, batch, sampler, brng)
            # ---- E1: pick the ADE axis this step is ABOUT -------------------------------------
            # With an axis-conditioned encoder the propagation depends on the axis, so a single
            # forward is only valid for ONE axis. Sample one of the pair's TRUE axes and restrict
            # the whole step (positive, corrupted negative, InfoNCE swaps) to it.
            # This costs NOTHING: 97% of pairs carry exactly one true axis (measured mean 1.04 of
            # 34), and faithful_bce already supervised only the true axes -- the other 33 logits
            # never received gradient for this pair. So the step count is unchanged; what changes
            # is that the FLOW now knows which axis it is serving.
            axes_t = None
            if _axis_cond:
                _ax = np.zeros(len(ph), dtype=np.int64)
                _has = np.zeros(len(ph), dtype=bool)
                for _i in range(len(ph)):
                    _tr = np.flatnonzero(pos_y[_i] > 0)
                    if len(_tr):
                        _ax[_i] = int(brng.choice(_tr)); _has[_i] = True
                # a row with no true axis keeps an all-zero mask, so it contributes nothing to the
                # loss -- never fabricate a label just to have something to condition on.
                _py = np.zeros_like(pos_y)
                _py[np.flatnonzero(_has), _ax[_has]] = 1.0
                pos_y = _py
                axes_t = torch.from_numpy(_ax).to(self.device)
            pos_y_t = torch.from_numpy(pos_y).to(self.device)   # mask must match CUDA logits
            # PU mask on the corrupted negative: supervise neg=0 ONLY at the positive's axes where
            # NEITHER negative drug independently carries the axis. An axis a neg drug carries is left
            # UNKNOWN (not a hard 0) -- that pair could be a real undocumented interaction, exactly the
            # discovery target we must not train against. (drug_axis_profile = per-drug carrier table.)
            prof = getattr(sampler, "profile", None)
            if bool(getattr(self.config.loss, "faithful_neg_hard", False)) and prof is not None:
                # CORRUPTED-ENDPOINT PU mask (the principled neg-mask fix). The old both-endpoint mask
                # over-masked: corruption preserves ONE endpoint, which tautologically carries the
                # positive's axes -> 0/N negatives survive -> positives-only BCE. A plain hard-0
                # (neg_sel=pos_y) UNDER-masks -> false negatives on the very axes the changed drug
                # legitimately carries (concentrated on discovery targets). Fix: check ONLY the CHANGED
                # drug's profile, so we supervise neg=0 where the corrupted endpoint doesn't carry it.
                # the CHANGED drug = the endpoint that is NEITHER original endpoint. sample_corrupted
                # canonicalizes (min,max), so `nh != ph` alone mis-IDs the changed drug ~16.6% of the
                # time (when the preserved TAIL sorts into the nh slot): it then returns pt (a preserved
                # positive endpoint), whose profile tautologically carries the positive's axes -> the
                # negative gets fully masked (neg_sel=0) at exactly the trained axes = positives-only
                # over-masking, the very thing --faithful-neg-hard removes. The new drug is provably
                # != ph (known-pair/self rejected in sampling) and != pt (a==b rejected), so exclude both.
                # Mask by the CHANGED drug's profile ("changed" = not equal to EITHER original endpoint).
                # Normal corruption preserves one endpoint -> exactly one drug is changed. The RARE
                # _rand_pair fallback in sample_corrupted replaces BOTH endpoints -> both are changed, so
                # OR both profiles (else nt's carried axes would be wrongly supervised as confident-0).
                nh_ch = ((nh != ph) & (nh != pt))[:, None]                 # [n,1] nh not a preserved endpoint
                nt_ch = ((nt != ph) & (nt != pt))[:, None]
                carry_h = (prof[nh] > 0); carry_t = (prof[nt] > 0)         # [n,34] each
                neg_carries = np.where(nh_ch & nt_ch, carry_h | carry_t,   # fallback: both endpoints changed
                                       np.where(nh_ch, carry_h, carry_t)   # normal: the single changed drug
                                       ).astype(pos_y.dtype)
                neg_sel_t = torch.from_numpy(pos_y * (1.0 - neg_carries)).to(self.device)
            elif bool(getattr(self.config.loss, "faithful_neg_hard", False)):
                neg_sel_t = pos_y_t                                    # no profile -> hard 0 fallback
            elif prof is not None:
                neg_carries = ((prof[nh] > 0) | (prof[nt] > 0)).astype(pos_y.dtype)   # [n, 34]
                neg_sel_np = pos_y * (1.0 - neg_carries)
                # GUARD (audit-r3 CB-1): this DEFAULT both-endpoint mask OVER-masks. Corruption preserves
                # one endpoint, whose drug_axis_profile tautologically carries the positive's axes (it is
                # the OR over positives — stage0_data._build_drug_axis_profile), so neg_carries==1 on every
                # pos_y axis -> neg_sel collapses to ~0 -> training degenerates to POSITIVES-ONLY BCE
                # (AUROC ~0.5). It is flag-gated (config default False) for equivalence-harness discipline,
                # but the collapse is otherwise SILENT. Make it LOUD once per run. (Numeric path unchanged:
                # neg_sel_np == the old expression, so valid --faithful-neg-hard runs never reach here.)
                if not getattr(self, "_negmask_warned", False):
                    _surv = float((neg_sel_np > 0).sum()); _tot = float((pos_y > 0).sum())
                    if _tot > 0 and _surv / _tot < 0.05:
                        import warnings as _warnings
                        _warnings.warn(
                            f"[NEG-MASK COLLAPSE] default PU mask supervised only {_surv:.0f}/{_tot:.0f} "
                            f"({100 * _surv / _tot:.1f}%) negative axes -> effectively POSITIVES-ONLY BCE "
                            f"(discrimination will collapse toward AUROC 0.5). Pass --faithful-neg-hard "
                            f"for the correct changed-drug PU mask.", RuntimeWarning, stacklevel=2)
                        self._negmask_warned = True
                neg_sel_t = torch.from_numpy(neg_sel_np).to(self.device)
            else:
                neg_sel_t = pos_y_t
            self.opt.zero_grad()
            with torch.autocast(device_type=_adt, dtype=torch.bfloat16, enabled=amp_on):
                # keep the (optionally Transformer-refined) EncoderOutput so the CL head sees the SAME
                # pair_repr the decoder scores — CL then shapes exactly the representation used at test.
                def _enc(h_np, t_np):
                    """encode_pairs, conditioned on this step's axis when the encoder supports it.
                    The corrupted negative and the InfoNCE swaps use the SAME axis as the positive,
                    because faithful_bce scores them at the positive's axes -- conditioning them on
                    a different axis would compare flows that answered different questions."""
                    if _axis_cond:
                        return self.encoder.encode_pairs(train_kg, torch.from_numpy(h_np),
                                                         torch.from_numpy(t_np), self.node_feat,
                                                         axes=axes_t)
                    return self.encoder.encode_pairs(train_kg, torch.from_numpy(h_np),
                                                     torch.from_numpy(t_np), self.node_feat)
                enc_pos = _enc(ph, pt)
                enc_neg = _enc(nh, nt)
                p_logits = self.decoder(enc_pos.pair_repr)
                # AdditiveDecoder stashes its parts on the module; the NEGATIVE call overwrites
                # them, so capture the positive's parts here or the aux loss supervises the wrong
                # rows. (Nothing else reads last_parts, so a non-additive decoder yields None.)
                _parts = getattr(self.decoder, "last_parts", None)
                # WHAT THE INTERACTION OBJECTIVE CONTRASTS ON.
                # Plain decoders: the pair logit, as before.
                # ADDITIVE decoder: the pair logit is logit_add + excess, and logit_add MOVES when
                # the partner changes (s_B changes with it). Contrasting the full logit could then
                # be satisfied by the SOLO head learning "the true partner is a more dangerous
                # drug" -- which is exactly the single-drug shortcut this objective exists to
                # destroy, re-entering through the back door. Contrast the INTERACTION TERM so the
                # two contributions sharpen each other instead of cancelling.
                p_ctr = p_logits if _parts is None else _parts["excess"]
                n_logits = self.decoder(enc_neg.pair_repr)
                pos_w = None
                if self.slice_oracle is not None:
                    # One weight per (row, axis) cell, built from the POSITIVE pair's own slice.
                    # SIDER covers 11.3% of pairs, so ~89% of cells get 1.0 and the re-weighting
                    # only bites on the covered part -- do not expect it to move the headline much.
                    K = int(pos_y_t.shape[1])
                    wm = np.ones((len(ph), K), dtype=np.float32)
                    rr, aa = np.nonzero(pos_y > 0)
                    if len(rr):
                        wm[rr, aa] = self.slice_oracle.weights(
                            ph[rr], pt[rr], aa,
                            emergent=float(self.config.train.emergent_weight),
                            obvious=float(self.config.train.obvious_weight),
                            obvious_partial=(None if float(getattr(
                                self.config.train, "obvious_partial_weight", -1.0)) < 0
                                else float(self.config.train.obvious_partial_weight)))
                    pos_w = torch.from_numpy(wm).to(p_logits.device)
                loss = faithful_bce_loss(p_logits, pos_y_t, n_logits, neg_sel_t,
                                         adv_temp=float(getattr(self.config.loss, "adv_temp", 0.0)),
                                         pos_w=pos_w)
                # ---- AUXILIARY single-drug supervision (additive decoder) -----------------------
                # Without it, logit = logit_add + excess is unidentified: any constant could move
                # between the two terms and `excess` would stop meaning "requires both drugs".
                # Masked to COVERED drugs -- for an uncovered drug the absence of an axis is absence
                # of evidence, so supervising it as a negative would teach the head a falsehood.
                _saw = float(getattr(self.config.train, "solo_aux_weight", 0.0))
                if _parts is not None and self.slice_oracle is not None and _saw > 0.0:
                    _o = self.slice_oracle
                    _dv = p_logits.device
                    _yh = torch.as_tensor(_o.solo[ph], dtype=p_logits.dtype, device=_dv)
                    _yt = torch.as_tensor(_o.solo[pt], dtype=p_logits.dtype, device=_dv)
                    _mh = torch.as_tensor(_o.cov[ph], dtype=p_logits.dtype, device=_dv).unsqueeze(1)
                    _mt = torch.as_tensor(_o.cov[pt], dtype=p_logits.dtype, device=_dv).unsqueeze(1)
                    _bce = F.binary_cross_entropy_with_logits
                    _num = ((_bce(_parts["solo_head"].float(), _yh, reduction="none") * _mh).sum()
                            + (_bce(_parts["solo_tail"].float(), _yt, reduction="none") * _mt).sum())
                    _den = ((_mh.sum() + _mt.sum()) * float(_yh.shape[1])).clamp(min=1.0)
                    loss = loss + _saw * (_num / _den)
                # INTERACTION objective (fix single-drug propensity): partner-swap margin. Re-pair each
                # positive's head with a RANDOM partner (permuted batch tail) and require the true pair to
                # beat it by `interaction_margin` at the positive's labeled axes. If the model ignores the
                # partner (score depends only on one drug), true and swapped scores coincide -> margin is
                # violated -> gradient pushes them apart -> the score MUST use the partner = the interaction.
                im = float(getattr(self.config.loss, "interaction_margin", 0.0))
                imode = getattr(self.config.loss, "interaction_mode", "margin")
                knegs = int(getattr(self.config.loss, "interaction_negs", 1))
                if (im > 0.0 or imode == "infonce") and len(ph) > 1 and knegs >= 1:
                    pmask = (pos_y_t > 0).float()                          # [P,34]
                    known = getattr(sampler, "known", frozenset())
                    _key = lambda a, b: (a, b) if a < b else (b, a)
                    # PARTNER POOL (audit-r7 MAJ-2). Partners were drawn as `pt[rng.permutation(len(ph))]`,
                    # i.e. only from the CURRENT BATCH's tails, so the number of distinct negatives was
                    # capped by batch_queries, not by K. Measured at the co-main setting (bs=4, K=4) on the
                    # real label set: mean 1.51 valid / 1.04 DISTINCT partners per row, and 29.6% of rows
                    # had an EMPTY denominator (every draw invalid -> logp_true = 0 -> zero interaction
                    # gradient) -- while still paying K full encode_pairs forwards. "K=4 contrastive
                    # negatives" was false. Draw from the sampler's global train-drug pool instead, so K is
                    # the real number of negatives and is independent of the batch size.
                    _pool = getattr(sampler, "pool", None)
                    _pool = np.asarray(_pool) if _pool is not None and len(_pool) else None
                    neg_stack = []; neg_valid = []; neg_changed = []       # K partner-swap negatives + validity
                    for _ki in range(knegs):
                        if _pool is not None:
                            st = _pool[brng.integers(0, len(_pool), size=len(ph))].astype(pt.dtype)
                        else:                                              # no pool -> legacy batch-tail draw
                            st = pt[brng.permutation(len(ph))]
                        # WHICH endpoint the new drug replaces, 50/50 -- and then CANONICALIZE the
                        # resulting pair. Both halves of this are load-bearing (audit-r8, measured):
                        #
                        #  (a) ORIENTATION. stage0 asserts every positive is canonical (col0 < col1) and
                        #      sample_corrupted returns a canonical key, so the model NEVER sees head>tail
                        #      -- except here, where (ph, st) was encoded verbatim: 31.25% of swapped
                        #      negatives had head>tail. The encoder is asymmetric (pair_repr =
                        #      [tail->head flow ; head->tail flow]), so a zero-parameter rule "is this pair
                        #      canonical?" separated true from swapped at AUROC 0.656. The interaction
                        #      objective could satisfy itself on ORIENTATION instead of on the partner --
                        #      the same class of confound audit-r7 A2 removed from the eval negatives.
                        #
                        #  (b) WHICH ENDPOINT. Preserving ph always preserved the LOWER-id drug (positives
                        #      are canonical), so InfoNCE only ever asked "given the min-id drug, which
                        #      partner is real?" and never contrasted on the other endpoint. The BCE
                        #      negative already corrupts head/tail 45.8%/54.2%; now InfoNCE matches it.
                        #
                        # `st` remains THE CHANGED DRUG either way, so the PU carve-out below (prof[st])
                        # and the known-pair check are unaffected -- only the encoded orientation changes.
                        swap_head = brng.random(len(ph)) < 0.5
                        keep_ep = np.where(swap_head, pt, ph)              # the preserved endpoint
                        sa = np.minimum(keep_ep, st).astype(ph.dtype)      # canonical (min, max)
                        sb = np.maximum(keep_ep, st).astype(pt.dtype)
                        # A swapped negative is INVALID if it reproduces the true pair (st equals the
                        # endpoint it replaced), if it is a self-pair (st equals the PRESERVED endpoint),
                        # or if it is itself a KNOWN interacting pair (a false negative). Invalid ones are
                        # dropped from the softmax denominator so they contribute no spurious signal.
                        same = (st == pt) | (st == ph)
                        knownhit = np.array([_key(int(sa[i]), int(sb[i])) in known for i in range(len(ph))])
                        valid = ~(same | knownhit)
                        enc_s = _enc(sa, sb)
                        _sl = self.decoder(enc_s.pair_repr)                # [P,34]
                        _sp = getattr(self.decoder, "last_parts", None)
                        neg_stack.append(_sl if _sp is None else _sp["excess"])
                        neg_valid.append(torch.from_numpy(valid.astype(np.float32)).to(self.device))
                        # PU CARVE-OUT (audit-r7 MAJ-3). The BCE branch above deliberately leaves an axis
                        # UNKNOWN when the CHANGED drug independently carries it -- "that pair could be a
                        # real undocumented interaction, exactly the discovery target we must not train
                        # against". InfoNCE had no such carve-out, so it pushed P(true partner) up against
                        # swapped partners that provably carry the axis: measured 10.2% of valid negatives
                        # and 9.8% of the (negative, axis) cells it trained toward 0. That is training
                        # directly against G2 (novelty discovery). Mark those cells and drop them from the
                        # per-axis denominator below. The swapped drug IS the changed drug by construction
                        # (the head is preserved), so no changed-endpoint disambiguation is needed here.
                        if prof is not None:
                            neg_changed.append(torch.from_numpy((prof[st] > 0).astype(np.float32)).to(self.device))
                        else:
                            neg_changed.append(torch.zeros_like(neg_stack[-1]))
                    neg_stack = torch.stack(neg_stack, dim=0)              # [K,P,34]
                    nv = torch.stack(neg_valid, dim=0).unsqueeze(-1)       # [K,P,1]
                    nc = torch.stack(neg_changed, dim=0)                   # [K,P,34] partner carries axis
                    if imode == "infonce":                                # true partner wins vs K valid randoms
                        temp = float(getattr(self.config.loss, "interaction_temp", 1.0))
                        cat = torch.cat([p_ctr.unsqueeze(0), neg_stack], dim=0) / temp     # [1+K,P,34]
                        # per-(K,P,1) validity AND per-(K,P,34) PU carve-out -> a [1+K,P,34] mask
                        vmask = (nv * (1.0 - nc)).expand_as(neg_stack)
                        vmask = torch.cat([torch.ones_like(cat[:1]), vmask], dim=0)         # true always valid
                        cat = cat.masked_fill(vmask == 0, float("-inf"))   # invalid/carved negs leave the denominator
                        logp_true = torch.log_softmax(cat.float(), dim=0)[0]   # fp32 softmax; log P(true partner) [P,34]
                        # An axis whose ENTIRE denominator was carved/invalid gives logp_true == 0 (softmax
                        # over the single true logit). Including it would silently dilute the mean toward 0
                        # and read as "the objective is satisfied" when it simply had nothing to contrast
                        # against. Restrict the mean to axes with >=1 surviving negative.
                        has_neg = (vmask[1:].sum(dim=0) > 0).float()       # [P,34]
                        eff = pmask * has_neg
                        inter = -(logp_true * eff).sum() / eff.sum().clamp(min=1.0)
                    else:                                                  # triplet margin ranking
                        # NOTE (audit-r7): the PU carve-out `nc` is applied in the InfoNCE branch
                        # only. margin mode still contrasts against negatives whose swapped partner
                        # provably carries the axis (~10% of valid negatives), i.e. it can train
                        # against a genuine undocumented interaction. Left as-is deliberately: the
                        # deployed recipe is --interaction-mode infonce, and silently changing the
                        # margin objective would make the historical margin-vs-infonce ablation
                        # incomparable. If margin is ever promoted, mask it the same way.
                        if bool(getattr(self.config.loss, "interaction_hard", False)):
                            neg = neg_stack.masked_fill(nv == 0, float("-inf")).max(dim=0).values
                        else:
                            neg = (neg_stack * nv).sum(0) / nv.sum(0).clamp(min=1.0)   # masked mean over valid
                        anyvalid = (nv.sum(0) > 0).float()                 # [P,1] rows with >=1 valid neg
                        inter = (torch.relu(im - (p_ctr - neg)) * pmask * anyvalid).sum() \
                            / (pmask * anyvalid).sum().clamp(min=1.0)
                    loss = loss + inter
                if cl_w > 0.0:
                    # SupCon over the batch's positive pairs: same class == share >=1 ADE axis.
                    z = self.cl_head(enc_pos.pair_repr)
                    m = (pos_y_t > 0).float()
                    pos_mask = (m @ m.t()) > 0
                    loss = loss + cl_w * supcon_loss(
                        z, pos_mask, temperature=float(self.config.fusion.cl_temperature))
            # NON-FINITE STEP GUARD -- the decision MUST be collective. all_reduce_grads_ below is
            # a collective op: if one rank skipped it and another did not, the ranks either hang or
            # walk away with different weights (silent corruption, not a crash). So every rank votes
            # with all_reduce_mean and they all take the same branch. Skipping one poisoned step is
            # strictly better than taking it: clip_grad_norm_ does NOT save us, because a single NaN
            # gradient makes the total norm NaN and scales EVERY gradient to NaN.
            _ok = 1.0 if bool(torch.isfinite(loss).item()) else 0.0
            _ok = ddp.all_reduce_mean(_ok, self.device)
            if _ok < 1.0:
                self.opt.zero_grad(set_to_none=True)
                n_skipped += 1
                bar.update(1)
                continue
            loss.backward()
            # Data-parallel reduction BEFORE clipping and BEFORE the step, in that order:
            #  - before clip, so the norm is computed on the true global gradient (clipping each
            #    rank's local gradient first would clip a different, larger-variance quantity);
            #  - before step, obviously, or each rank would walk its own way.
            # No-op with world_size == 1, so the single-GPU path is bit-identical to before.
            ddp.all_reduce_grads_(self._ddp_params)
            if self.config.train.grad_clip:
                torch.nn.utils.clip_grad_norm_(self._ddp_params, self.config.train.grad_clip)
            self.opt.step()
            if self._sched_per_step:
                self.scheduler.step()          # warmup+cosine advances per OPTIMIZER step
            if self.ema is not None:
                self.ema.update(self._ddp_params)   # after the step: all ranks are identical here
            losses.append(float(loss.detach()))
            bar.update(1)
            bar.set_postfix(loss=f"{np.mean(losses):.4f}")
        bar.close()
        if n_skipped:
            # Loud, and proportional: a couple of skipped steps is a transient spike, a large
            # fraction means the run is diverging and the epoch mean below is not trustworthy.
            frac = n_skipped / max(len(starts), 1)
            print(f"[train] SKIPPED {n_skipped} non-finite steps ({frac:.1%}) in epoch {epoch + 1}",
                  flush=True)
            if frac > 0.10:
                raise FloatingPointError(
                    f"{frac:.1%} of steps were non-finite in epoch {epoch + 1}: the model is "
                    f"diverging, not hitting an occasional spike. Lower --lr, add warmup "
                    f"(--lr-schedule cosine --warmup-epochs 1), or disable --amp.")
        # Each rank averaged only its own shard; report the true epoch mean.
        local = float(np.mean(losses)) if losses else float("nan")
        return ddp.all_reduce_mean(local, self.device) if losses else local

    def fit(self, split, sampler, rng, *, run_dir: Optional[str] = None,
            resume_ckpt: Optional[str] = None) -> dict:
        # build the (stable) val/test KGs + initial fact/query split
        mech = bool(getattr(self.config.train, "mechanism_only", False))
        train_kg, valid_kg, test_kg, fq, _ = make_split_kgs(
            self.bundle.graph, self.bundle.labels, split, self.scheme, rng, self.skeleton,
            mechanism_only=mech)
        self._query_rows = fq.train_query_rows
        # ---- LR SCHEDULE ------------------------------------------------------------------
        # Installed HERE, not in __init__, because steps-per-epoch is only knowable once the
        # train/fact split exists. Mirrors _faithful_epoch exactly: rows are sharded across ranks
        # (ddp.shard_rows) and chunked by batch_queries, so every rank takes the same step count
        # and therefore walks the identical LR curve.
        if str(getattr(self.config.train, "lr_schedule", "plateau")) == "cosine":
            _bs = max(2, self.config.train.batch_queries)
            _spe = max(1, math.ceil(len(self._query_rows) / max(1, ddp.get_world_size()) / _bs))
            _warm = max(0, int(round(float(getattr(self.config.train, "warmup_epochs", 0.0)) * _spe)))
            # Horizon defaults to max_epochs, which is almost always wrong: max_epochs is 100 while
            # runs early-stop near 20-40, and cos(pi*0.2)=0.81 means the LR barely moved. Set
            # train.cosine_horizon to the epoch count the run is actually expected to reach.
            _hz = int(getattr(self.config.train, "cosine_horizon", 0) or 0) or int(max_ep)
            _total = max(_warm + 1, _hz * _spe)

            def _lr_lambda(step: int) -> float:
                if step < _warm:
                    return (step + 1) / float(_warm + 1)
                prog = (step - _warm) / float(max(_total - _warm, 1))
                return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.opt, _lr_lambda)
            self._sched_per_step = True
            if ddp.is_main():
                print(f"[train] LR cosine: {_spe} steps/epoch, warmup {_warm} steps "
                      f"({self.config.train.warmup_epochs} ep), horizon {_hz} ep = {_total} steps",
                      flush=True)
        # move the (static) split KGs to device ONCE — avoids re-copying ~3.26M edge tensors
        # host->device on every _propagate call (full-graph path). No-op on CPU.
        train_kg = train_kg.to(self.device)
        valid_kg = valid_kg.to(self.device); test_kg = test_kg.to(self.device)
        self.valid_kg, self.test_kg = valid_kg, test_kg

        self._use_bar = bool(getattr(self.config.train, "progress", True))
        start_epoch, best_val, best_epoch = 0, -1.0, 0
        logger = None
        if run_dir:
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            # rank 0 only: the file is opened in append mode, so N handles would not corrupt it, but
            # the self-chaining sbatch counts its LINES to detect epoch progress -- one writer keeps
            # that count equal to the epoch count regardless of how many ranks are running.
            logger = JsonlLogger(Path(run_dir) / "metrics.jsonl") if ddp.is_main() else None
        if resume_ckpt:
            ck = load_checkpoint(resume_ckpt)
            restore_into(ck, encoder=self.encoder, decoder=self.decoder,
                         featurizer=self.featurizer, bundle=self.bundle,
                         all_rel_prop=self.all_rel_prop, config=self.config)
            if self.cl_head is not None and ck.get("cl_head_state") is not None:
                self.cl_head.load_state_dict(ck["cl_head_state"])   # exact CL-head resume
            # exact mid-training resume: optimizer momentum + LR scheduler + RNG position
            load_training_state(ck, optimizer=self.opt, scheduler=self.scheduler,
                                np_gen=rng, device=self.device)
            start_epoch = int(ck["epoch"]) + 1
            bm = ck.get("best_metric")
            best_val = bm if bm is not None else -1.0   # 0.0 is a valid AUPR, not falsy
            best_epoch = int(ck.get("best_epoch", start_epoch - 1))
            if ddp.is_main():
                print(f"[resume] from {resume_ckpt}: continue at epoch {start_epoch} "
                      f"(best_val_aupr={best_val:.4f})", flush=True)
            # every rank restored the SAME file, but re-broadcast anyway: it costs ~1.2 MB once and
            # makes "all ranks hold identical weights" true by construction rather than by assumption.
            ddp.sync_params_([self.encoder, self.decoder, self.featurizer, self.cl_head])

        max_ep = self.config.train.max_epochs
        bar_live = self._use_bar and sys.stderr.isatty()
        # `bad` = #epochs since the best val so far. On a fresh run (start_epoch=0, best_epoch=0) this
        # is 0; on RESUME it must be reconstructed from best_epoch, else a self-chaining server run that
        # was interrupted mid-non-improving-window restarts the patience window every relaunch and
        # early-stops at an interruption-dependent (non-reproducible) epoch. history is log-only.
        history, bad = [], max(0, start_epoch - 1 - best_epoch)
        ebar = _make_bar(range(start_epoch, max_ep), desc="train", enabled=self._use_bar)
        for epoch in ebar:
            if self.config.train.kg_rebuild_per_epoch:
                train_kg, fq = rebuild_train_kg(self.bundle.graph, self.bundle.labels,
                                                split, self.scheme, rng, self.skeleton,
                                                mechanism_only=mech)
                train_kg = train_kg.to(self.device)     # keep rebuilt KG on device too
                self._query_rows = fq.train_query_rows
            loss = self._faithful_epoch(split, train_kg, sampler, rng,
                                        epoch=epoch, total=max_ep)
            # ABORT ON DIVERGENCE (2026-08-09). grad_clip does NOT protect against this: once any
            # gradient is NaN, clip_grad_norm_ computes a NaN norm and multiplies EVERY gradient by
            # NaN, so one bad step poisons the whole model. Measured: ourmodel_s2_v2fullneg went
            # loss 2.42 -> 2.75 -> NaN at epoch 3 and then burned eight more epochs producing NaN
            # scores that the evaluator scored 1.0. Stop here, loudly (non-zero exit -> the sbatch
            # mails FAIL), instead of spending a GPU-day writing checkpoints from dead weights.
            if not np.isfinite(loss):
                raise FloatingPointError(
                    f"training diverged: epoch {epoch + 1} loss={loss}. Weights are NaN; every "
                    f"metric computed from here on is meaningless. Lower --lr, disable --amp, or "
                    f"reduce depth/aggregation scale, then restart FRESH (do not resume: "
                    f"checkpoint.pt may already hold NaN weights).")
            # FINITE-BUT-EXPLODED guard (2026-08-09). The NaN check above missed the failure that
            # actually happened: ourmodel_random_v2_v3 went loss 0.62 -> 15.16 -> pinned at ~17.7,
            # every value FINITE, with val_aupr at chance (0.5114). Nothing stopped it, so it spent
            # the rest of the epoch budget -- plus a queued 24h chain link -- training a dead model.
            # Thresholds are deliberately loose (5x the running floor, or +5.0 absolute, and never
            # before epoch 3) so ordinary early-training noise cannot trip them: the smoke run's
            # 2.26 -> 2.04 -> 1.21 is nowhere near, while 0.62 -> 15.16 clears it by 3x.
            # Known gap: on RESUME the floor restarts empty, so the first epoch of a new chain link
            # cannot fire. Acceptable -- it re-establishes a floor from that link's own first epoch.
            _floor = getattr(self, "_loss_floor", None)
            if _floor is not None and epoch >= 2 and loss > max(5.0 * _floor, _floor + 5.0):
                raise FloatingPointError(
                    f"training diverged: epoch {epoch + 1} loss={loss:.4f} vs running floor "
                    f"{_floor:.4f}. Finite but exploded -- the model has collapsed (check "
                    f"val_accuracy ~0.5 / val_kappa ~0 in metrics.jsonl). best.pt still holds the "
                    f"pre-collapse weights and is safe to evaluate; checkpoint.pt does NOT, so "
                    f"restart FRESH rather than resuming.")
            self._loss_floor = loss if _floor is None else min(_floor, loss)
            # audit-r7 A3: the VALIDATION negatives are drawn from a dedicated FIXED generator, not
            # from the training `rng`. Previously they were redrawn every epoch off the training
            # stream, so (a) `improved = val_aupr > best_val` took a running max over a sequence
            # whose pure negative-draw sd is ~0.0073 AUPR -- i.e. best.pt was partly selected on
            # negative-sampling luck -- and (b) two models saw different validation sets, so their
            # best.pt were selected under different conditions. Under --split all this is the ONLY
            # selection signal and the only metric produced, so it decides which weights generate
            # every candidate. A fresh eval_neg_rng() per epoch yields the SAME draw each time.
            # Under data parallelism only rank 0 evaluates: the monitor fold is capped at
            # train.val_monitor_max_pairs and every rank holds identical weights (gradients were
            # all-reduced), so replicating it would be pure duplicated work. The resulting
            # val_aupr is then BROADCAST -- every rank must take the same improved/early-stop
            # branch or they desynchronize and the next allreduce hangs.
            # EVALUATE AND SAVE THE SAME WEIGHTS. With EMA on, both the reported val_aupr and
            # best.pt/checkpoint.pt come from the averaged weights; reporting one number while
            # writing the other would make best.pt a model that was never measured.
            # No try/finally on purpose: wrapping this block would force re-indenting it, and the
            # only ways out are (a) normal flow, which restores below, or (b) an exception that
            # propagates out of fit() and ends the process -- nothing reads the weights after that.
            # The one in-loop raise (the non-finite guard) happens in _faithful_epoch, i.e. BEFORE
            # this swap, so it can never leave the shadow installed.
            _ema_backup = self.ema.swap_in(self._ddp_params) if self.ema is not None else None
            if ddp.is_main():
                val = eval_split(self.encoder, self.decoder, valid_kg, self.node_feat,
                                 self.bundle.labels, self._val_monitor_idx(split), sampler,
                                 eval_neg_rng("val"), batch_size=self._eval_batch())
                val_aupr = val["overall"].get("aupr", float("nan"))
            else:
                val, val_aupr = {"overall": {}}, float("nan")
            val_aupr = ddp.broadcast_float(val_aupr, self.device)
            if not self._sched_per_step:
                # ReduceLROnPlateau consumes the metric; the cosine LambdaLR is advanced per
                # optimizer step instead and must NOT be stepped again here.
                self.scheduler.step(val_aupr if not np.isnan(val_aupr) else 0.0)
            # Accuracy / macro-F1 / Cohen's kappa are what SumGNN, KnowDDI and EmerGNN all report
            # on the DrugBank protocol, and Accuracy is in the TWOSIDES protocol our multi-label
            # setting matches. per_axis_metrics has always computed them; only the log line dropped
            # them, so the runs were silently missing three metrics the field expects to see.
            # Meaningful here because build_eval_pairs makes the set balanced 1:1 -- they must NOT
            # be reused on an imbalanced 1:R set.
            o = val["overall"]
            rec = {"epoch": epoch, "loss": loss, "val_aupr": val_aupr,
                   "val_auroc": o.get("auroc"), "val_mrr": o.get("mrr"),
                   "val_ap50": o.get("ap50"), "val_f1_macro": o.get("f1_macro"),
                   "val_accuracy": o.get("accuracy"), "val_kappa": o.get("kappa"),
                   "val_n_axes": o.get("n_axes_scored")}
            history.append(rec)
            if logger and ddp.is_main():
                logger.log(rec)
            improved = (not np.isnan(val_aupr)) and val_aupr > best_val
            if improved:
                best_val, best_epoch, bad = val_aupr, epoch, 0
                # rank 0 only: concurrent writers would interleave into a corrupt file, and every
                # rank holds identical weights anyway (gradients are all-reduced each step).
                if run_dir and ddp.is_main():
                    save_checkpoint(Path(run_dir) / "best.pt", encoder=self.encoder,
                                    decoder=self.decoder, featurizer=self.featurizer,
                                    config=self.config, bundle=self.bundle,
                                    all_rel_prop=self.all_rel_prop, epoch=epoch,
                                    best_metric=best_val, best_epoch=best_epoch,
                                    cl_head=self.cl_head, np_gen=rng)
            else:
                bad += 1
            # BACK TO THE RAW WEIGHTS BEFORE checkpoint.pt. best.pt above is the model we
            # report and deploy, so it holds the EMA weights that were just evaluated. But
            # checkpoint.pt is the RESUME state, and the optimizer moments in it belong to the raw
            # trajectory -- restoring EMA weights alongside raw moments would resume a model the
            # optimizer never saw. Raw weights + the shadow (saved separately) restore exactly.
            if _ema_backup is not None:
                self.ema.swap_out(self._ddp_params, _ema_backup)
                _ema_backup = None
            # checkpoint EVERY epoch (atomic) so an interrupt loses <=1 epoch; full training
            # state (optimizer/scheduler/RNG) is saved for exact resume.
            if run_dir and ddp.is_main():
                save_checkpoint(Path(run_dir) / "checkpoint.pt", encoder=self.encoder,
                                decoder=self.decoder, featurizer=self.featurizer,
                                config=self.config, bundle=self.bundle,
                                all_rel_prop=self.all_rel_prop, epoch=epoch,
                                best_metric=best_val, best_epoch=best_epoch, optimizer=self.opt,
                                scheduler=self.scheduler, cl_head=self.cl_head, np_gen=rng,
                                ema=self.ema)
            # Hold the other ranks until rank 0's write is on disk. Nothing in-run READS the file, but
            # this makes the guarantee unconditional: whenever a rank leaves epoch N -- including via
            # the early-stop break or a walltime kill landing between ranks -- checkpoint.pt is a
            # complete epoch-N file, which is exactly what the self-chaining resume assumes.
            if _ema_backup is not None:      # defensive: normally cleared above
                self.ema.swap_out(self._ddp_params, _ema_backup)
            if run_dir:
                ddp.barrier()
            if bar_live:
                ebar.set_postfix(loss=f"{loss:.4f}", val=f"{val_aupr:.4f}",
                                 best=f"{best_val:.4f}", bad=bad)
            elif ddp.is_main():
                print(f"[train] epoch {epoch + 1}/{max_ep} loss={loss:.4f} "
                      f"val_aupr={val_aupr:.4f} best={best_val:.4f} bad={bad}", flush=True)
            if bad >= self.config.train.patience:
                # `bad` derives from the BROADCAST val_aupr, so this condition is bit-identical on
                # every rank: they all break on the same epoch and no rank is left in an allreduce.
                if ddp.is_main():
                    print(f"[train] early stop at epoch {epoch + 1}: no val_aupr improvement "
                          f"for {bad} epochs (patience={self.config.train.patience}; "
                          f"best epoch {best_epoch + 1} @ {best_val:.4f})", flush=True)
                break
        ebar.close()
        if logger:
            logger.close()
        return {"history": history, "best_val_macro_aupr": best_val,
                "best_epoch": best_epoch}

    def _val_monitor_idx(self, split) -> np.ndarray:
        """Frozen subsample of the validation set used for the PER-EPOCH early-stop signal.

        Needed because _eval_batch() ties evaluation to the TRAINING batch (4) so the model is
        scored on the receptive field it was trained for. That is correct, but it also multiplies
        the number of eval batches by ~64x versus the old infer.batch_size=256: at full scale the
        validation fold runs to tens of thousands of pairs, i.e. >10k subgraph extractions EVERY
        epoch, which would dominate the wall clock and starve training.

        The cap applies ONLY to the per-epoch monitor. The held-out TEST evaluation
        (Trainer.evaluate, called once) always uses the complete set, so no reported metric is
        subsampled. The subsample is drawn once with a FIXED seed and cached, so it is identical
        across epochs, across models and across seeds -- best.pt is therefore selected on the same
        rows for both arms, which is the whole point of freezing the val negatives (audit-r7 A3).
        Set train.val_monitor_max_pairs = 0 to disable."""
        idx = np.asarray(split.val_idx)
        cap = int(getattr(self.config.train, "val_monitor_max_pairs", 0) or 0)
        if cap <= 0 or len(idx) <= cap:
            return idx
        cached = getattr(self, "_val_mon_cache", None)
        if cached is not None and cached[0] == (len(idx), cap):
            return cached[1]
        sel = np.sort(np.random.default_rng(EVAL_MONITOR_SEED).choice(len(idx), size=cap, replace=False))
        sub = idx[sel]
        self._val_mon_cache = ((len(idx), cap), sub)
        print(f"[train] per-epoch val monitor subsampled {len(idx)} -> {cap} pairs "
              f"(frozen seed; held-out TEST is never subsampled)", flush=True)
        return sub

    def _eval_batch(self) -> int:
        """Batch size for every evaluation pass (audit-r7 A1/A4).

        Shares infer.serve_batch_size with discovery so eval and serve run the SAME regime. Safe to
        raise above the training batch only because the encoder now holds nodes-per-pair invariant
        (stage2_encoder.nodes_per_pair); before that, evaluating at infer.batch_size=256 scored the
        model on 4.7 nodes/pair against the 300 it trained on -- a different function. The value is
        still bounded by graph reachability, not just speed: B=64 reaches the full 300 nodes/pair,
        B=256 saturates at 178. Identical for both arms, so the A-vs-B comparison stays under one
        common regime."""
        from .stage6_infer import serve_batch_size
        return serve_batch_size(self.config)

    def evaluate(self, eval_kg, idx, sampler, rng, *, bootstrap: int = 0) -> dict:
        return eval_split(self.encoder, self.decoder, eval_kg, self.node_feat,
                          self.bundle.labels, idx, sampler, rng,
                          batch_size=self._eval_batch(), bootstrap=bootstrap)


def _selftest() -> None:
    from .config import PipelineConfig
    from .stage0_data import load_stage0
    from .stage1_split import make_splitter
    from .registry import autoload, build_featurizer, build_encoder, build_decoder
    import tempfile
    autoload()
    # both co-main encoders must train through the SAME Trainer on the inductive split.
    # (transductive per-entity baselines — distmult/gcn/complex/rgcn/compgcn — are refused on s1
    #  by design; smoke_e2e (8a) asserts that guard fires, so they are not exercised here.)
    for enc_name in ("emergnn", "knowddi"):
        cfg = PipelineConfig.smoke_config(split_kind="s1", encoder=enc_name,
                                          decoder="linear")
        cfg.loss.name = "faithful_bce"
        bundle = load_stage0(cfg)
        arp = rel_layout(bundle.graph.relation_vocab.num_base)["all_rel_prop"]
        feat = build_featurizer(cfg); enc = build_encoder(cfg, bundle.graph)
        dec = build_decoder(cfg, in_dim=enc.out_dim)
        rng = np.random.default_rng(0)
        split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, rng)
        sampler = NegativeSampler(cfg, bundle.known_pairs, split.train_drugs, bundle.drug_axis_profile)
        tr = Trainer(cfg, enc, dec, feat, bundle, all_rel_prop=arp)
        with tempfile.TemporaryDirectory() as d:
            out = tr.fit(split, sampler, rng, run_dir=d)
            assert np.isfinite(out["history"][0]["loss"]), out
            test = tr.evaluate(tr.test_kg, split.test_idx, sampler, rng)
        print(f"  [{enc_name}] epoch0 loss={out['history'][0]['loss']:.4f} "
              f"best_val_aupr={out['best_val_macro_aupr']:.4f} "
              f"test_aupr={test['overall'].get('aupr', float('nan')):.4f}")
    # fusion path: EmerGNN + Transformer + CL (config 4) trains, evals, checkpoints, resumes
    from .config import FusionConfig
    cfg = PipelineConfig.smoke_config(split_kind="s1", encoder="emergnn", decoder="linear",
                                      fusion=FusionConfig(use_transformer=True, use_cl=True,
                                                          cl_weight=0.1))
    cfg.loss.name = "faithful_bce"
    bundle = load_stage0(cfg)
    arp = rel_layout(bundle.graph.relation_vocab.num_base)["all_rel_prop"]
    feat = build_featurizer(cfg); enc = build_encoder(cfg, bundle.graph)
    dec = build_decoder(cfg, in_dim=enc.out_dim)
    rng = np.random.default_rng(0)
    split = make_splitter(cfg).split(bundle.labels.pairs.numpy(), bundle.drug_dates, rng)
    sampler = NegativeSampler(cfg, bundle.known_pairs, split.train_drugs, bundle.drug_axis_profile)
    tr = Trainer(cfg, enc, dec, feat, bundle, all_rel_prop=arp)
    assert isinstance(tr.encoder, FusedEncoder) and tr.cl_head is not None
    with tempfile.TemporaryDirectory() as d:
        out = tr.fit(split, sampler, rng, run_dir=d)
        assert np.isfinite(out["history"][0]["loss"]), out
        assert (Path(d) / "best.pt").exists()
        ck = load_checkpoint(str(Path(d) / "best.pt"))
        assert ck.get("cl_head_state") is not None and any(
            k.startswith("transformer.") for k in ck["encoder_state"])   # readout persisted
        tr.fit(split, sampler, rng, run_dir=d, resume_ckpt=str(Path(d) / "checkpoint.pt"))
    print(f"  [emergnn+tr+cl] epoch0 loss={out['history'][0]['loss']:.4f} "
          f"best_val_aupr={out['best_val_macro_aupr']:.4f}")
    print("[stage5] OK faithful_bce train (emergnn + knowddi + emergnn+Transformer+CL), eval, ckpt")


if __name__ == "__main__":
    _selftest()

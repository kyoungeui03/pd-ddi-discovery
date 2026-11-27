"""distributed.py — single-node multi-GPU data parallelism for the training loop.

WHY NOT torch.nn.parallel.DistributedDataParallel
--------------------------------------------------
DDP's reducer is armed inside `module.forward()` and expects exactly one forward per
backward. This trainer never calls forward(): it calls `encoder.encode_pairs(...)` K+2 = 6
times per optimizer step (positive, corrupted negative, and K InfoNCE partner swaps) and
`decoder(...)` on each result, then does a single `loss.backward()`. Wrapping the encoder in
DDP would either raise ("forward called N times before backward") or silently reduce the
wrong set of gradients.

So we do the reduction explicitly. After `loss.backward()`, every gradient is all-reduced
with SUM and divided by world_size. That is *exactly* the quantity DDP computes -- DDP only
adds bucketed overlap of the allreduce with backward, which buys nothing here: this model is
297,062 parameters (~1.2 MB), and one step takes ~0.25 s, so the communication is far below
the noise floor. In exchange the implementation is auditable in one function.

EQUIVALENCE
-----------
With world_size W and per-rank batch B, one step consumes W*B pairs and applies the mean of
their per-rank mean gradients. That equals plain SGD at batch W*B **only when each rank's
batch has the same size** -- otherwise the smaller shards are over-weighted. `shard_rows`
therefore truncates every rank to the same number of rows, and the epoch loop derives its
step count from that common length, which ALSO prevents the classic deadlock where one rank
runs an extra step and blocks forever in allreduce.

RECEPTIVE FIELD IS UNCHANGED
----------------------------
Each rank extracts its own subgraph for its own B pairs under the same node budget, so
nodes_per_pair (= train.subgraph_max_nodes / train.batch_queries = 300) is identical to the
single-GPU run. Data parallelism changes the OPTIMIZATION (effective batch W*B, 1/W as many
steps per epoch), not the model function.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import torch


def is_dist() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def get_rank() -> int:
    return torch.distributed.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return torch.distributed.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def setup(device_pref: str = "cuda") -> tuple:
    """Initialize the process group from torchrun/SLURM env. No-op when launched normally.

    Returns (rank, world_size, device). `device` is the CUDA device this rank owns, so the
    caller must use it instead of a bare "cuda" (otherwise every rank lands on cuda:0)."""
    if "RANK" not in os.environ or int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        dev = torch.device(device_pref if (device_pref != "cuda" or torch.cuda.is_available()) else "cpu")
        return 0, 1, dev
    use_cuda = device_pref == "cuda" and torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    torch.distributed.init_process_group(backend=backend)
    rank = torch.distributed.get_rank()
    world = torch.distributed.get_world_size()
    if use_cuda:
        local = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        torch.cuda.set_device(local)
        dev = torch.device(f"cuda:{local}")
    else:
        dev = torch.device("cpu")
    if rank == 0:
        print(f"[ddp] world_size={world} backend={backend} device={dev}", flush=True)
    return rank, world, dev


def teardown() -> None:
    if is_dist():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def barrier() -> None:
    if is_dist():
        torch.distributed.barrier()


def shard_rows(rows: np.ndarray) -> np.ndarray:
    """This rank's slice of an already-shuffled row array, EQUAL-SIZED across ranks.

    Strided (`rows[rank::world]`) rather than contiguous so a rank never gets a systematically
    'early' or 'late' region of the permutation. The tail that does not divide evenly is
    dropped -- at 314,452 rows and world<=4 that is at most 3 rows per epoch, and every rank
    reshuffles each epoch, so nothing is permanently excluded. Equal sizes are REQUIRED: they
    keep the gradient average unweighted and keep every rank on the same step count (a rank
    with one extra step would hang the others in allreduce)."""
    w = get_world_size()
    if w <= 1:
        return rows
    n = (len(rows) // w) * w
    return rows[:n][get_rank()::w]


def all_reduce_grads_(params: Sequence[torch.nn.Parameter]) -> None:
    """SUM-then-mean every gradient in place. Call AFTER backward, BEFORE opt.step().

    The tricky part is params whose .grad is None on SOME ranks. That happens for real here: the
    InfoNCE term is skipped when a batch yields no valid partner-swap negative (`has_neg`), and the
    margin branch is conditional, so on one rank a parameter can be untouched while another rank
    has a gradient for it. Filtering on `p.grad is not None` per rank would then build DIFFERENT
    flat buffers on different ranks -- a size mismatch that NCCL turns into a hang, not an error.

    So presence is agreed on FIRST (one uint8 vector, all-reduced with MAX). A parameter that has a
    gradient on at least one rank is zero-filled on the ranks that lack it -- zero IS that rank's
    true contribution, since it means its loss had no term involving that parameter. A parameter
    that has a gradient on NO rank is left as None, exactly as in a single-process run, so Adam
    keeps skipping it entirely (materializing zeros there would silently start applying weight
    decay to it)."""
    if not is_dist():
        return
    w = float(get_world_size())
    dev = next((p.device for p in params if p is not None), torch.device("cpu"))
    present = torch.tensor([1 if p.grad is not None else 0 for p in params],
                           dtype=torch.uint8, device=dev)
    torch.distributed.all_reduce(present, op=torch.distributed.ReduceOp.MAX)
    grads = []
    for p, has in zip(params, present.tolist()):
        if not has:
            continue                      # no rank used it -> leave .grad None everywhere
        if p.grad is None:
            p.grad = torch.zeros_like(p)  # this rank contributed nothing to it this step
        grads.append(p.grad)
    if not grads:
        return
    # One flat buffer instead of len(grads) small collectives: this model has ~30 tensors and
    # NCCL launch latency dominates at that size.
    flat = torch._utils._flatten_dense_tensors(grads)
    torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
    flat /= w
    for g, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
        g.copy_(synced)


def all_reduce_mean(value: float, device: torch.device) -> float:
    """Mean of a scalar across ranks (for logging a loss that each rank computed on its own shard)."""
    if not is_dist():
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
    return float(t.item() / get_world_size())


def broadcast_float(value: Optional[float], device: torch.device, src: int = 0) -> float:
    """Send rank `src`'s scalar to every rank.

    Used for the validation metric: only rank 0 evaluates (the val fold is capped at 2,000
    pairs, so replicating it on every rank would be pure waste), but EVERY rank must take the
    same early-stop / best-checkpoint branch or they desynchronize."""
    if not is_dist():
        return float(value if value is not None else float("nan"))
    t = torch.tensor([float(value if value is not None else float("nan"))],
                     dtype=torch.float64, device=device)
    torch.distributed.broadcast(t, src=src)
    return float(t.item())


def sync_params_(modules: Sequence[torch.nn.Module], src: int = 0) -> None:
    """Broadcast rank `src`'s weights and buffers to all ranks.

    Called once after construction (and after any checkpoint restore) so every rank starts
    from bit-identical weights. Without it the ranks would average gradients computed from
    DIFFERENT models, which is not data-parallel SGD -- it is nothing at all."""
    if not is_dist():
        return
    for m in modules:
        if m is None:
            continue
        for t in list(m.parameters()) + list(m.buffers()):
            torch.distributed.broadcast(t.data, src=src)

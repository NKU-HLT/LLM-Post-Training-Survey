"""Teacher-forced scoring from the exact distributions used for decoding."""
import math
from decimal import Decimal
import torch


def validate(engine, prompt, prefix, actions):
    if not prompt or not actions or len(prefix) >= engine.cfg['max_tokens']:
        raise ValueError("Require prompt, action(s), and remaining budget")
    if engine.eos in prefix or len(set(actions)) != len(actions):
        raise ValueError("Terminal prefix or repeated action")
    if any(type(t) is not int or t < 0 for t in prompt + prefix + list(actions)):
        raise ValueError("Invalid token ID")


def inspect_distribution(distribution, targets):
    """Read the actual post-mask weights, never a second approximation to them.
    The returned diagnostics have shape [lanes, targets, 6]. No CPU sync here.
    """
    order, weights, scaled, sorted_pre, cdf = distribution
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(order.size(1), device=order.device).expand_as(order))
    idx = rank.gather(1, targets)
    prev = cdf.gather(1, (idx-1).clamp_min(0)).masked_fill(idx == 0, 0.)
    return torch.stack((sorted_pre.gather(1, idx), weights.gather(1, idx),
                        idx.float(), prev, cdf.gather(1, idx), scaled.gather(1, targets)), -1)


def describe(values, top_p):
    pre, post, rank, prev, cdf, scaled = values
    if not all(math.isfinite(x) for x in values) or not (0 <= post <= 1 and 0 <= pre <= 1):
        raise FloatingPointError("Non-finite or invalid distribution")
    # Match the float32 comparison in decoder.nucleus, including equality.
    masked = int(rank) > 0 and prev >= top_p
    if masked != (post == 0):
        raise FloatingPointError("Weight disagrees with top-p mask; inspect possible underflow")
    return dict(before=pre, after=post, rank=int(rank), cdf_before=prev,
                cdf_at=cdf, scaled_logit=scaled, excluded=masked)


def compact_number(logp):
    if logp is None:
        return 0.0
    p = math.exp(logp)
    # JSON strings for subnormal/underflow cases: never claim a structural zero.
    return p if p >= 2.2250738585072014e-308 else format(Decimal(str(logp)).exp(), '.16E')


def finish(details, endpoint, actions, thresholds):
    if len(actions) != len(endpoint):
        raise ValueError("Endpoint/action mismatch")
    path = [v["after"] for v in details]
    first = next((i for i, p in enumerate(path) if not p), None)
    lr = None if first is not None else math.fsum(map(math.log, path))
    scores = {}
    for t, v in zip(actions, endpoint, strict=True):
        ld = None if lr is None or not v["after"] else lr + math.log(v["after"])
        scores[str(t)] = dict(v, log_occupancy=ld, occupancy=compact_number(ld),
            above={str(e): ld is not None and ld >= math.log(e) for e in thresholds})
    return dict(path=path, trace=details, reach=compact_number(lr), log_reach=lr,
                first_zero=first, reachable=first is None, actions=scores)


def forced_scores(engine, jobs, width, device, prefill, advance):
    """Use first logits from prompt alone, then consume one recorded token per step.
    jobs: list of (prompt_ids, generated_prefix_ids, endpoint_token_ids).
    advance receives the full fixed-width column of previous tokens.
    """
    if not jobs:
        return []
    if len(jobs) > width:
        raise ValueError("Too many lanes")
    for job in jobs:
        validate(engine, *job)
    lens = [len(u) for _, u, _ in jobs]
    steps = max(lens)+1
    k = max(len(a) for _, _, a in jobs)
    targets = torch.zeros((steps, width, k), dtype=torch.long)
    for row, (_, u, actions) in enumerate(jobs):
        targets[:len(u), row, 0] = torch.tensor(u, dtype=torch.long)
        targets[len(u), row, :len(actions)] = torch.tensor(actions)
    targets = targets.to(device)
    traces = []
    for step in range(steps):
        dist = prefill([p for p, _, _ in jobs]) if not step else advance(targets[step-1, :, :1])
        traces.append(inspect_distribution(dist, targets[step])[:len(jobs)])
    records = torch.stack(traces).cpu().tolist()
    top_p = float(torch.tensor(engine.cfg['top_p'], dtype=torch.float32))
    result = []
    for row, (_, u, actions) in enumerate(jobs):
        path = [describe(records[i][row][0], top_p) for i in range(len(u))]
        final = [describe(v, top_p) for v in records[len(u)][row][:len(actions)]]
        result.append(finish(path, final, actions, engine.cfg.get('thresholds', [])))
    return result

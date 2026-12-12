"""Prospective one-switch probes and whole-wall replay audits."""
import hashlib


def first_trigger(decisions, eligible):
    """Stop at the first eligible action, without enumerating later opportunities."""
    return next((decision for decision in decisions if eligible(decision)), None)


def wall_mean(rotations):
    """One entry per seat. None means no trigger, never a missing replay."""
    if set(rotations) != set(range(4)):
        raise ValueError("incomplete rotation group")
    return sum(0 if v is None else v for v in rotations.values()) / 4


def audit_wall(seed, key, every=17):
    label = f"replay-audit-v1|{key}|{seed}".encode()
    return int.from_bytes(hashlib.sha256(label).digest()[:8], "big") % every == 0


def verify_branches(specs, batched, singleton, validate):
    """Audit all actions and futures of a sampled wall, independently of batch size."""
    checked = []
    for spec, result in zip(specs, batched, strict=True):
        validate(spec, result)
        one = singleton(spec)
        validate(spec, one)
        if result.final_scores != one.final_scores:
            two = singleton(spec)
            validate(spec, two)
            if one.final_scores != two.final_scores:
                raise ValueError("inconsistent singleton replay")
        checked.append(one)
    return checked

"""Fit equal-budget single-rotation and rotating discard heads on frozen features."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from eval_provenance import file_sha256


BATCH = 128
EPOCHS = 4
PRIOR = 0.05
LOG_PRIOR = math.log(PRIOR / (1 - PRIOR))
ARMS = ("repeat", "rotate")
WIDTH = 1024


def initial_seat(wall, key):
    label = f"near-tie-learn:{wall}:{key}".encode()
    return hashlib.blake2s(label, digest_size=8).digest()[0] % 4


def matched_indices(wall, seat, index, key):
    """Order by a predeclared score-independent hash and trim at block level."""
    pools = [[] for _ in range(4)]
    seen = set()
    for i, (w, s, ix) in enumerate(zip(wall, seat, index, strict=True)):
        if not 0 <= s < 4 or ix < 0 or (w, s, ix) in seen:
            raise ValueError("invalid or duplicated rotation row")
        seen.add((w, s, ix))
        label = f"rotation-v1|{key}|{w}|{s}|{ix}".encode()
        relative = (int(s) - initial_seat(w, key)) % 4
        pools[relative].append((hashlib.sha256(label).digest(), i))
    size = min(map(len, pools))
    if not size:
        raise ValueError("empty relative rotation pool")
    return np.array([[i for _, i in sorted(pool)[:size]] for pool in pools])


def load_rows(path, first, key):
    with np.load(path, allow_pickle=False) as data:
        rows = {k: data[k] for k in ("wall", "seat", "index", "bucket", "reward", "choices", "x")}
        if data["key"].item() != key or data["first"].item() != first:
            raise ValueError(f"{path.name}: wrong training panel")
    n = len(rows["wall"])
    for name, a in rows.items():
        shape = {"x": (n, WIDTH), "choices": (n, 3)}.get(name, (n,))
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"{path.name}: malformed {name}")
        if name in ("reward", "x") and a.dtype.kind not in "fiu":
            raise ValueError(f"{path.name}: non-real {name}")
        if name not in ("reward", "x") and a.dtype.kind not in "iu":
            raise ValueError(f"{path.name}: expected integer {name}")
    wall, bucket, choices = rows["wall"], rows["bucket"], rows["choices"]
    if np.any((wall < first) | (wall >= first + 100)) or np.any(bucket >= 36) or np.any(bucket < 0):
        raise ValueError("wall or bucket outside its assigned range")
    if (not np.isin(rows["reward"], [2, 1, 0, -3]).all()
            or not np.isin(choices[:, 2], [0, 1]).all()
            or np.any((choices[:, :2] < 0) | (choices[:, :2] >= 37))
            or np.any(choices[:, 0] == choices[:, 1])):
        raise ValueError("unexpected reward or discard choices")
    return rows


def add_centers(hist, prior, rows, key):
    """Use only the untrimmed initial seat. Each wall contributes once."""
    walls = rows["wall"]
    for w in np.unique(walls):
        mask = (walls == w) & (rows["seat"] == initial_seat(w, key))
        if not mask.any():
            continue
        rewards = np.unique(rows["reward"][mask])
        if len(rewards) != 1:
            raise ValueError("conflicting placement for the initial seat")
        buckets = np.unique(rows["bucket"][mask])
        outcome = np.array([float(rewards[0]), 1.0])
        hist[w % 5, buckets] += outcome / len(buckets)
        prior[w % 5] += outcome


def held_out_centers(hist, prior):
    centers = []
    for fold in range(5):
        other = np.arange(5) != fold
        sums, counts = hist[other].sum(0).T
        reward, count = prior[other].sum(0)
        if count <= 0:
            raise ValueError("empty baseline training fold")
        centers.append((sums + 36 * reward / count) / (counts + 36))
    return np.array(centers, dtype=np.float32)


def save_atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(data, tmp)
    tmp.replace(path)


def snapshot(head):
    h = hashlib.sha256()
    for name, t in sorted(head.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_block(head, optimizer, rows, indices, centers, step, device):
    wall, bucket = rows["wall"][indices], rows["bucket"][indices]
    target = rows["reward"][indices] - centers[wall % 5, bucket]
    advantage = torch.as_tensor(target, device=device, dtype=torch.float32)
    choices = torch.as_tensor(rows["choices"][indices], device=device, dtype=torch.long)
    features = torch.as_tensor(rows["x"][indices], device=device, dtype=torch.float32)
    order = np.random.default_rng(20270121 + step).permutation(len(indices))
    for offset in range(0, len(order), BATCH):
        batch = torch.as_tensor(order[offset:offset + BATCH], device=device)
        scores = head(features[batch]).gather(1, choices[batch, :2])
        delta = scores[:, 1] - scores[:, 0]
        probability = torch.sigmoid(LOG_PRIOR + delta)
        ratio = torch.where(choices[batch, 2].bool(), probability / PRIOR,
                            (1 - probability) / (1 - PRIOR))
        loss = -(ratio * advantage[batch]).mean() + 0.1 * delta.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


def fit(features, output, first, groups, key, device, guard=lambda: None, expected=None):
    if first < 0 or key < 0 or groups <= 0 or groups % 100 or key == 20260711:
        raise ValueError("use complete 100-wall training blocks on a separate key")
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    hist = np.zeros((5, 36, 2))
    prior = np.zeros((5, 2))
    files = [features / f"b{i:03}.npz" for i in range(groups // 100)]
    inventory = []
    pools = []
    counts = np.zeros(4, dtype=np.int64)
    for i, path in enumerate(files):
        guard()
        digest = file_sha256(path)
        data = load_rows(path, first + 100 * i, key)
        selected = matched_indices(data["wall"], data["seat"], data["index"], key)
        add_centers(hist, prior, data, key)
        inventory.append(digest)
        pools.append(selected)
        counts += data["choices"][selected, 2].sum(axis=1, dtype=np.int64)
    centers = held_out_centers(hist, prior)
    sizes = [pool.shape[1] for pool in pools]
    plan = dict(minima=sizes, runner_counts=counts.tolist(), rows_per_arm=4 * sum(sizes),
                steps_per_arm=4 * sum(math.ceil(n / BATCH) for n in sizes))
    if expected is not None and plan != expected:
        raise ValueError("matched rows or optimizer budget differ from the frozen plan")
    identity = dict(first=first, groups=groups, key=key, features=inventory,
                    trainer=file_sha256(__file__), device=str(device), torch=str(torch.__version__),
                    centers=hashlib.sha256(centers.tobytes()).hexdigest())
    schedule = [(epoch, int(b)) for epoch in range(EPOCHS)
                for b in np.random.default_rng(20270111 + epoch).permutation(len(files))]
    initial = None
    for arm in ARMS:
        head = torch.nn.Linear(WIDTH, 37, device=device)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.1)
        cp = output / f"{arm}.resume.pt"
        start = steps = 0
        first_digest = None
        if cp.exists():
            state = torch.load(cp, map_location="cpu", weights_only=True)
            if state["identity"] != identity or state["arm"] != arm:
                raise ValueError("checkpoint belongs to a different run")
            head.load_state_dict(state["head"])
            opt.load_state_dict(state["optimizer"])
            start, steps = state["next"], state["steps"]
            first_digest = state["first_epoch"]
        for i, (epoch, b) in enumerate(schedule[start:], start):
            guard()
            if file_sha256(files[b]) != inventory[b]:
                raise ValueError("features changed during training")
            data = load_rows(files[b], first + 100 * b, key)
            indices = pools[b][epoch if arm == "rotate" else 0]
            train_block(head, opt, data, indices, centers, i, device)
            steps += math.ceil(len(indices) / BATCH)
            if i + 1 == len(files):
                first_digest = snapshot(head)
                if initial is not None and initial != first_digest:
                    raise ValueError("first-epoch tensors disagree")
            save_atomic(cp, dict(identity=identity, arm=arm, next=i + 1, steps=steps,
                                 first_epoch=first_digest, head=head.state_dict(),
                                 optimizer=opt.state_dict()))
        if steps != plan["steps_per_arm"] or not first_digest or initial not in (None, first_digest):
            raise ValueError("inconsistent optimizer budget or first-epoch tensors")
        initial = first_digest
        save_atomic(output / f"{arm}.pth", head.cpu().state_dict())
    receipt = dict(identity=identity, first_epoch=initial, **plan)
    tmp = output / "fit.json.partial"
    tmp.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(output / "fit.json")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--key", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(fit(**vars(args)))

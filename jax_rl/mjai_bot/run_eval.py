"""
R4 评测入口:LeanJax(挑战者,mjai-log 引擎)vs Mortal v4(冠军)1v3 复式对局。

神圣协议参数(与价值线 -2.50/-1.96 系列直接可比):
  seed_key=20260711, seed_start=10000 起连续铺,pt=[90,45,0,-135]。
用法(WSL,Mortal .venv):
  JAX_PLATFORMS=cpu python run_eval.py <params.pkl> [--games 100] [--seed-start 10000]
    [--iters 1]  # 每 iter 跑 games 局,seed 自动续铺
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import subprocess
from pathlib import Path

PROJECT = Path.home() / "Projects" / "better_mortal"
MORTAL_DIR = os.environ.get("MORTAL_DIR", str(PROJECT / "Mortal" / "mortal"))
sys.path.insert(0, MORTAL_DIR)
if eval_lib := os.environ.get("RIICHI_EVAL_LIBRIICHI"):
    sys.path.insert(0, eval_lib)
import numpy as np
import torch
from model import Brain, DQN
from engine import MortalEngine  # Mortal 侧引擎(champion)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
# LeanJaxEngine 延迟到真用时才导入:它拖进 jax/mahjax,而 Mortal 格式挑战者只需要 torch+libriichi,
# 服务器上的 Mortal venv 没装 jax。

import libriichi
from libriichi.arena import OneVsThree
from eval_provenance import file_sha256, write_receipt

PTS = np.array([90.0, 45.0, 0.0, -135.0])


def cap_gpu_mem(device: str) -> None:
    """按 GPU_MEM_FRAC 给本进程的显存封顶(评测/探针与 trainer 共用一块卡)。
    2026-09-16:探针每个分片的 PyTorch 缓存能涨到 6-17GB,4 个分片就把 47GB 占满,
    trainer 每 4000 步重生子进程时分配不到几 GB 直接 CUDA OOM 退出(两次,第一次丢了 48 小时训练)。"""
    frac = float(os.environ.get("GPU_MEM_FRAC", "0") or 0)
    if frac > 0 and str(device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(frac, torch.device(device).index or 0)


def load_champion(state_file: str, device: str, amp: str = "auto") -> MortalEngine:
    state = torch.load(state_file, weights_only=True, map_location="cpu")
    cfg = state["config"]
    version = cfg["control"].get("version", 1)
    brain = Brain(version=version, conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"]).eval()
    dqn = DQN(version=version).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])
    return MortalEngine(
        brain, dqn, is_oracle=False, version=version,
        device=torch.device(device),
        # auto = 历史行为(GPU 上开 AMP)。off 用于验证/加速:GPU fp32 应与 CPU fp32 逐局一致
        enable_amp=(device != "cpu") if amp == "auto" else (amp == "on"),
        enable_rule_based_agari_guard=True, name="mortal-v4",
    )


class EnsembleEngine:
    """均值 Q 集成(patches/snapshot_ensemble):各成员给同一批局面打分,取平均 Q 的 argmax。
    libriichi 只读 engine_type / name / is_oracle / version / enable_quick_eval / enable_rule_based_agari_guard
    与 react_batch。另记与第一个成员选不同动作的决策数,看集成实际改了多少。"""

    def __init__(self, members: list, name: str):
        m = members[0]
        assert m.version != 1 and all(x.version == m.version for x in members), "成员须同一观测版本(2-5)"
        self.engine_type = "mortal"
        self.members, self.name = members, name
        self.device, self.version, self.is_oracle = m.device, m.version, m.is_oracle
        self.enable_amp, self.enable_quick_eval = m.enable_amp, m.enable_quick_eval
        self.enable_rule_based_agari_guard = m.enable_rule_based_agari_guard
        self.decision_count = self.disagree_count = 0

    def react_batch(self, obs, masks, invisible_obs):
        try:
            with torch.autocast(self.device.type, enabled=self.enable_amp), torch.inference_mode():
                obs = torch.as_tensor(np.stack(obs, axis=0), device=self.device)
                masks = torch.as_tensor(np.stack(masks, axis=0), device=self.device)
                qs = torch.stack([m.dqn(m.brain(obs), masks) for m in self.members])
                q = qs.mean(0)
                actions = q.argmax(-1)
                self.decision_count += len(actions)
                self.disagree_count += int((actions != qs[0].argmax(-1)).sum())
            return actions.tolist(), q.tolist(), masks.tolist(), [True] * len(actions)
        except Exception as ex:
            import traceback
            raise Exception(f"{ex}\n{traceback.format_exc()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params")
    ap.add_argument("--games", type=int, default=100, help="每 iter 局数(须为 4 的倍数)")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--seed-key", type=int, default=20260711)
    ap.add_argument("--champion",
                    default=os.environ.get("MORTAL_V4", str(PROJECT / "baseline" / "mortal_v4.pth")))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--amp", default="auto", choices=("auto", "on", "off"),
                    help="Mortal 引擎的 AMP。auto=GPU 开/CPU 关(历史口径);off=GPU 上也走 fp32")
    ap.add_argument("--log-dir", default=str(PROJECT / "runs" / "leanjax_eval"))
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--obs", default="lean", choices=("lean", "v2"))
    ap.add_argument("--challenger-type", default="leanjax", choices=("leanjax", "mortal", "ensemble"),
                    help="mortal = 价值线 Mortal 格式权重(v11/rl1_best 等),与冠军同引擎同动作空间;"
                         "ensemble = params 为逗号分隔的多个 Mortal 格式权重,均值 Q 集成")
    ap.add_argument("--challenger-name", default=None,
                    help="写进牌谱 names 的名字;必须 != mortal-v4,否则 diag_gap 找不到挑战者座位")
    ap.add_argument("--record-provenance", action="store_true",
                    help="create a fresh log directory and write a run receipt after all rotations complete")
    ap.add_argument("--rotation-head", help="paired discard head, requires a Mortal challenger and --amp off")
    args = ap.parse_args()
    if args.rotation_head and (args.challenger_type != "mortal" or args.amp != "off"):
        ap.error("--rotation-head requires --challenger-type mortal --amp off")
    if args.amp == "off":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.games <= 0 or args.games % 4 or args.iters <= 0:
        ap.error("--games must be a positive multiple of 4 and --iters must be positive")
    run = None
    if args.record_provenance:
        directory = Path(args.log_dir)
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            ap.error("--record-provenance requires a fresh --log-dir")
        result = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"],
                                text=True, capture_output=True)
        params = args.params.split(",") if args.challenger_type == "ensemble" else [args.params]
        sources = [Path(__file__), HERE / "eval_provenance.py", Path(MORTAL_DIR) / "engine.py",
                   Path(MORTAL_DIR) / "model.py", Path(libriichi.__file__)]
        if args.rotation_head:
            params.append(args.rotation_head)
        if args.challenger_type == "mortal":
            sources.extend((HERE / "rotation_train.py", HERE / "rotation_policy.py"))
        native = sys.modules.get("libriichi.libriichi")
        if native is not None and native.__file__ != libriichi.__file__:
            sources.append(Path(native.__file__))
        if args.challenger_type == "leanjax":
            sources.extend((HERE / "jax_engine.py", HERE.parent / "net_lean.py",
                            HERE.parent / ("obs_lean.py" if args.obs == "lean" else "obs_v2.py")))
        run = {"first": args.seed_start, "groups": args.games // 4 * args.iters,
               "seed_key": args.seed_key, "pts": PTS.tolist(), "device": args.device,
               "args_amp": args.amp, "challenger_type": args.challenger_type,
               "challenger_sha256": [file_sha256(path) for path in params],
               "champion_sha256": file_sha256(args.champion),
               "code_commit": result.stdout.strip() if result.returncode == 0 else None,
               "source_sha256": {path.name: file_sha256(path) for path in sources},
               "torch_version": str(torch.__version__)}
    cap_gpu_mem(args.device)
    cham = load_champion(args.champion, args.device, args.amp)
    rotation_counts = None
    if args.challenger_type == "mortal":
        chal = load_champion(args.params, args.device, args.amp)
        chal.name = args.challenger_name or "challenger"
        if args.rotation_head:
            from rotation_policy import RotationCounts, install, load_head
            rotation_counts = RotationCounts(chal.device)
            install(chal, load_head(args.rotation_head, args.device), libriichi, rotation_counts)
    elif args.challenger_type == "ensemble":
        chal = EnsembleEngine([load_champion(p, args.device, args.amp) for p in args.params.split(",")],
                              name=args.challenger_name or "ensemble")
    else:
        from jax_engine import LeanJaxEngine
        chal = LeanJaxEngine(args.params, name=args.challenger_name or "leanjax",
                             channels=args.channels, blocks=args.blocks, obs=args.obs)
    if chal.name == cham.name:
        ap.error("challenger and champion must have distinct names")
    if run is not None:
        run.update(challenger_name=chal.name, champion_name=cham.name,
                   challenger_amp=getattr(chal, "enable_amp", None), champion_amp=cham.enable_amp,
                   tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                   tf32_cudnn=torch.backends.cudnn.allow_tf32)
    seeds_per_iter = args.games // 4
    total = np.zeros(4, np.int64)
    t0 = time.time()
    for i in range(args.iters):
        seed = args.seed_start + i * seeds_per_iter
        env = OneVsThree(disable_progress_bar=True, log_dir=args.log_dir)
        rankings = np.array(env.py_vs_py(
            challenger=chal, champion=cham,
            seed_start=(seed, args.seed_key), seed_count=seeds_per_iter,
        ))
        if rankings.shape != (4,) or rankings.sum() != args.games or (rankings < 0).any():
            raise ValueError("Incomplete arena rankings")
        total += rankings
        n = total.sum()
        avg_rank = total @ np.arange(1, 5) / n
        avg_pt = total @ PTS / n
        print(f"[iter {i}] n={n} rankings={total.tolist()} avg_rank={avg_rank:.4f} "
              f"avg_pt={avg_pt:+.3f} "
              f"fallback={getattr(chal, 'fallback_count', 0)}/{getattr(chal, 'decision_count', 0)} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if isinstance(chal, EnsembleEngine):
            print(f"[iter {i}] ensemble differs from member 0 on {chal.disagree_count}/{chal.decision_count} "
                  f"engine decisions", flush=True)
    if rotation_counts is not None:
        summary = rotation_counts.summary()
        print("rotation_head", json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)
        if run is not None:
            run["rotation_head"] = summary
    if run is not None:
        if total.sum() != 4 * run["groups"]:
            raise ValueError("Arena returned an incomplete placement histogram")
        run["rankings"] = total.tolist()
        write_receipt(args.log_dir, run)


if __name__ == "__main__":
    main()

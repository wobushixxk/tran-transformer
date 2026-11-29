"""
Tran-Transformer V6.1: 真实 200 条私有语料的同口径 A/B 基准
============================================================
回答一个具体问题：在真实数据上，V6 微专家 MoE 的 8.5 倍参数量到底值不值？

对照设置（同一份数据、同一 seed、同一 lr、同一步数）：
  1. BGE 原始余弦（不训练）      —— 路由器必须打败的下限
  2. LegacyDualTowerRouter      —— V4 单层双塔
  3. DualTowerTranRouter        —— V6 微专家 MoE 双塔
  4. 再在「硬标签」上各跑一遍    —— 检验“标签锐利度”是不是 A/B 结论的隐藏变量
  5. 数据量扫描（100/200/300/391）—— 检验“参数量收益”是否随数据量翻转

指标全部在**留出验证集**上算：
  val KL        —— 拟合 teacher 的程度
  hit@1 / hit@3 —— 只在每条 query 自己的候选池内排名（真实精排场景）
  best_*        —— 按 val KL 选出的最优权重（不是最后一步，避免“训练越久越差”被误读为架构问题）
  steps_to_half —— val KL 降到初始值一半所需步数（收敛速度）

用法：
    python bench_ab_real.py
    python bench_ab_real.py --steps 2000 --seeds 2 --label both --sweep
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from real_dataset import (
    DEFAULT_DATA_DIR,
    RealEnvironment,
    build_real_environment,
    evaluate_bge_baseline,
    evaluate_router,
)
from tran_router_v4 import DualTowerTranRouter, LegacyDualTowerRouter, device, set_seed

BASE_DIR = Path(__file__).resolve().parent


class ResidualRouter(nn.Module):
    """
    残差式路由：logits = s·cos(q, m) + α·backbone(q, m)，α 初始化为 0。

    为什么需要它：直接让双塔从零学一个 128 维投影，在 200 条样本上会把 BGE 原有的
    余弦结构破坏掉（实测 val KL 从 4.6 涨到 5.2，最优权重停在 step 0 = 不训练）。
    残差形式保证「训练不动就是 BGE」，任何梯度步只有在真能降低验证集 KL 时才会生效。
    """

    def __init__(self, backbone_cls, input_dim: int = 1024, proj_dim: int = 128,
                 logit_scale: float = 8.0, base_scale: float = 4.0) -> None:
        super().__init__()
        self.backbone = backbone_cls(input_dim=input_dim, proj_dim=proj_dim,
                                     logit_scale=logit_scale)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.base_scale = base_scale

    def forward(self, queries: torch.Tensor, memory_matrix: torch.Tensor,
                utilities: Optional[torch.Tensor] = None) -> torch.Tensor:
        q = F.normalize(queries, dim=-1)
        m = F.normalize(memory_matrix, dim=-1)
        base = (q @ m.T) * self.base_scale
        out = base + self.alpha * self.backbone(queries, memory_matrix, utilities)
        return out


# ==============================================================================
# 训练（与 train_distillation 同口径，但带周期验证 + 最优权重追踪）
# ==============================================================================
def train_one(
    model_cls: Type[nn.Module],
    env: RealEnvironment,
    steps: int,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    eval_every: int = 100,
) -> Dict[str, Any]:
    set_seed(seed)
    dim = env.train_queries.shape[1]
    model = model_cls(input_dim=dim, proj_dim=128, logit_scale=8.0).to(device)
    params = sum(p.numel() for p in model.parameters())
    mem = env.bank.get_matrix()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    kl_fn = nn.KLDivLoss(reduction="batchmean")

    def _val() -> Dict[str, float]:
        return evaluate_router(model, mem, env.val_queries, env.val_teacher,
                               env.val_cand_mask, env.val_gold_mask)

    init_val = _val()
    half_target = init_val["kl"] * 0.5
    best_val = dict(init_val)
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0
    steps_to_half: Optional[int] = None
    curve: List[Dict[str, Any]] = [
        {"step": 0, "train_kl": None, "val_kl": round(init_val["kl"], 6),
         "val_hit1": round(init_val["hit1"], 4), "val_hit3": round(init_val["hit3"], 4)}
    ]

    model.train()
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        logits = model(env.train_queries, mem)
        loss = kl_fn(F.log_softmax(logits, dim=-1), env.train_teacher)
        loss.backward()
        opt.step()

        if step % eval_every == 0 or step == steps:
            v = _val()
            curve.append({
                "step": step, "train_kl": round(loss.item(), 6), "val_kl": round(v["kl"], 6),
                "val_hit1": round(v["hit1"], 4), "val_hit3": round(v["hit3"], 4),
            })
            if steps_to_half is None and v["kl"] <= half_target:
                steps_to_half = step
            if v["kl"] < best_val["kl"]:          # 以验证集 KL 为准选权重
                best_val = dict(v)
                best_state = copy.deepcopy(model.state_dict())
                best_step = step

    elapsed = time.perf_counter() - t0

    # 训练到最后一刻的指标（体现“训练到底学了什么”）
    trained = _val()
    trained_train = evaluate_router(model, mem, env.train_queries, env.train_teacher,
                                    env.train_cand_mask, env.train_gold_mask)
    # 验证集最优权重（部署时实际会选这个；best_step=0 说明最优是「不训练」）
    model.load_state_dict(best_state)
    best = _val()

    cls_name = getattr(model_cls, "__name__", None) or getattr(
        getattr(model_cls, "func", None), "__name__", "model"
    )
    return {
        "model": cls_name,
        "params": params,
        "elapsed_sec": round(elapsed, 2),
        "ms_per_step": round(elapsed / steps * 1000, 2),
        "init_val_kl": round(init_val["kl"], 6),
        # 训练后
        "val_kl": round(trained["kl"], 6),
        "val_hit1": round(trained["hit1"], 4),
        "val_hit3": round(trained["hit3"], 4),
        "val_mrr": round(trained.get("mrr", 0.0), 4),
        "train_kl": round(trained_train["kl"], 6),
        "train_hit1": round(trained_train["hit1"], 4),
        # 最优
        "best_val_kl": round(best["kl"], 6),
        "best_val_hit1": round(best["hit1"], 4),
        "best_step": best_step,
        "steps_to_half": steps_to_half,
        "curve": curve,
        "model_obj": model,
    }


# ==============================================================================
# 报告
# ==============================================================================
def _header() -> str:
    return (f"{'模型':<22} {'参数量':>9} {'train_KL':>9} {'val_KL':>9} {'hit@1':>6} "
            f"{'hit@3':>6} {'MRR':>6} {'best@':>6} {'best@1':>6} {'ms/step':>8}  Δhit1/Δhit3/ΔKL")


def fmt_row(name: str, r: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> str:
    delta = ""
    if base:
        d1 = (r["val_hit1"] - base.get("hit1", 0.0)) * 100
        d3 = (r["val_hit3"] - base.get("hit3", 0.0)) * 100
        b_kl = base.get("kl", 1.0)
        dk = (b_kl - r["val_kl"]) / max(b_kl, 1e-9) * 100
        delta = f"  {d1:+5.1f}/{d3:+5.1f}/{dk:+6.1f}%"
    return (
        f"{name:<22} {r['params']:>9,} {r['train_kl']:>9.5f} {r['val_kl']:>9.5f} "
        f"{r['val_hit1']:>6.3f} {r['val_hit3']:>6.3f} {r['val_mrr']:>6.3f} "
        f"{r.get('best_step', -1):>6} {r.get('best_val_hit1', 0):>6.3f} {r['ms_per_step']:>8.2f}{delta}"
    )


def _verdict(legacy: Dict[str, Any], moe: Dict[str, Any], bge: Dict[str, float]) -> str:
    ratio = moe["params"] / max(legacy["params"], 1)
    d1 = (moe["val_hit1"] - legacy["val_hit1"]) * 100
    dk = (moe["val_kl"] - legacy["val_kl"]) / max(legacy["val_kl"], 1e-9) * 100
    vs_bge_1 = (legacy["val_hit1"] - bge["hit1"]) * 100
    if d1 >= 1.0 and moe["val_kl"] <= legacy["val_kl"]:
        head = f"MoE 值得：{ratio:.1f}× 参数换来 hit@1 {d1:+.1f}pp"
    elif d1 <= -1.0 or moe["val_kl"] > legacy["val_kl"]:
        head = f"MoE 不值得：{ratio:.1f}× 参数换来 hit@1 {d1:+.1f}pp / KL {dk:+.1f}%"
    else:
        head = f"MoE 与单层打平：{ratio:.1f}× 参数换来 hit@1 {d1:+.1f}pp / KL {dk:+.1f}%"
    best_note = ""
    if legacy.get("best_step", 1) == 0:
        best_note = ("；但两者 best@=0 —— 验证集最优都停在「不训练」，"
                     f"说明训练让 val_KL 从 {legacy.get('init_val_kl', 0):.3f} 变差到 "
                     f"{legacy['val_kl']:.3f}，200 条真实样本学不出可泛化的映射")
    single = moe["ms_per_step"] / max(legacy["ms_per_step"], 1e-6)
    tail = (f"；相对 BGE 基线 hit@1={bge['hit1']:.3f} 为 {vs_bge_1:+.1f}pp —— "
            f"{'都没打赢 BGE，问题在标签与样本量而非架构' if vs_bge_1 < 0 else '已超过 BGE'}"
            f"；单步耗时 {single:.1f}×")
    return head + tail + best_note


def run_sweep(args, mode_label: str = "soft") -> List[Dict[str, Any]]:
    """数据量扫描：固定记忆库，训练 query 从 100 增到上限，看 MoE 与单层的差距怎么变。"""
    out: List[Dict[str, Any]] = []
    max_train = 391
    points = sorted({p for p in args.sweep_points if 20 <= p <= max_train} | {max_train})

    print(f"\n{'=' * 96}")
    print(f"【数据量扫描 · {mode_label} 标签】记忆库固定 {args.library} 条，验证集固定 165 条")
    print(f"{'训练量':>6} {'Legacy hit@1':>13} {'MoE hit@1':>10} {'ΔMoE-Legacy':>12} "
          f"{'Legacy KL':>10} {'MoE KL':>9} {'MoE更优?':>9}")
    print("-" * 96)
    for n_train in points:
        env = build_real_environment(
            data_dir=args.data_dir, library_size=args.library, num_train=n_train,
            num_val=165, n_clusters=args.clusters,
            hard_threshold=9.5 if mode_label == "hard" else None, seed=42,
        )
        rl = train_one(LegacyDualTowerRouter, env, args.steps, lr=args.lr,
                       weight_decay=args.wd, seed=42, eval_every=args.eval_every)
        rm = train_one(DualTowerTranRouter, env, args.steps, lr=args.lr,
                       weight_decay=args.wd, seed=42, eval_every=args.eval_every)
        d1 = (rm["val_hit1"] - rl["val_hit1"]) * 100
        win = "是" if (d1 >= 0.5 and rm["val_kl"] <= rl["val_kl"]) else "否"
        print(f"{n_train:>6} {rl['val_hit1']:>13.3f} {rm['val_hit1']:>10.3f} "
              f"{d1:>+11.1f}pp {rl['val_kl']:>10.5f} {rm['val_kl']:>9.5f} {win:>9}")
        out.append({
            "n_train": n_train,
            "legacy": {k: v for k, v in rl.items() if k not in ("model_obj", "curve")},
            "moe": {k: v for k, v in rm.items() if k not in ("model_obj", "curve")},
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="真实语料 A/B：Legacy 双塔 vs V6 微专家 MoE")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--library", type=int, default=240, help="记忆库条数")
    ap.add_argument("--train", type=int, default=200, help="训练 query 条数")
    ap.add_argument("--val", type=int, default=165, help="验证 query 条数")
    ap.add_argument("--clusters", type=int, default=6, help="语义簇数量（面板主题色）")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay；实测 1e-2 会正则到学不动")
    ap.add_argument("--seeds", type=int, default=2, help="每个配置重复次数（取均值）")
    ap.add_argument("--label", choices=["soft", "hard", "both"], default="both")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--residual", action="store_true", default=True,
                    help="额外跑残差式路由（α 从 0 起，起步等价 BGE）")
    ap.add_argument("--sweep", action="store_true", help="额外跑数据量扫描")
    ap.add_argument("--sweep-points", default="100,200,300")
    ap.add_argument("--out", default=str(BASE_DIR / "bench_ab_real.json"))
    args = ap.parse_args()
    args.sweep_points = [int(x) for x in str(args.sweep_points).split(",") if x.strip()]

    report: Dict[str, Any] = {
        "config": {
            "data_dir": args.data_dir, "library": args.library, "train": args.train,
            "val": args.val, "clusters": args.clusters, "steps": args.steps,
            "lr": args.lr, "weight_decay": args.wd, "seeds": args.seeds,
            "device": str(device), "torch": torch.__version__,
        },
        "label_modes": {},
    }

    modes = ["soft", "hard"] if args.label == "both" else [args.label]
    for mode in modes:
        print(f"\n{'=' * 96}")
        print(f"【标签模式：{mode}】构建真实环境（{args.library} 条记忆 / {args.train} 训练 / {args.val} 验证）")
        env = build_real_environment(
            data_dir=args.data_dir, library_size=args.library, num_train=args.train,
            num_val=args.val, n_clusters=args.clusters,
            hard_threshold=9.5 if mode == "hard" else None, seed=42,
        )
        st = env.stats
        print(f"  记忆库 {st['memories']} 条（全量唯一 {st['distinct_memories_total']}，"
              f"配额池 {st['cluster_pool']}，覆盖 {st['n_clusters_in_library']} 个语义簇）")
        print(f"  样本: 训练 {st['n_train']} / 验证 {st['n_val']} | 库内候选不足跳过 {st['skipped_queries']} 条")
        print(f"  teacher: 原始 10 候选熵 {st['teacher_entropy_raw']:.3f} (ln10=2.303) -> "
              f"落库后 {st['teacher_entropy_mean']:.3f} | 每行非零 {st['nonzero_per_row']:.1f} 条")
        print("  语义簇: " + " | ".join(f"#{i} {n}" for i, n in env.topic_names.items()))

        bge, bge_scale = None, 8.0
        for sc in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
            r = evaluate_bge_baseline(env.bank, env.val_queries, env.val_teacher,
                                      env.val_cand_mask, env.val_gold_mask, scale=sc)
            if bge is None or r["kl"] < bge["kl"]:
                bge, bge_scale = r, sc
        bge_train = evaluate_bge_baseline(env.bank, env.train_queries, env.train_teacher,
                                          env.train_cand_mask, env.train_gold_mask, scale=bge_scale)

        print("\n" + "-" * 96)
        print(_header())
        print("-" * 96)
        print(f"{'BGE 余弦(不训练)':<22} {0:>9,} {'--':>9} {bge['kl']:>9.5f} "
              f"{bge['hit1']:>6.3f} {bge['hit3']:>6.3f} {bge.get('mrr', 0):>6.3f} "
              f"{'--':>6} {bge['hit1']:>6.3f} {0:>8.2f}   (scale={bge_scale:g})")

        mode_result: Dict[str, Any] = {
            "bge_baseline": {**{k: round(v, 6) for k, v in bge.items()}, "scale": bge_scale},
            "bge_baseline_train": {k: round(v, 6) for k, v in bge_train.items()},
            "stats": st,
            "runs": [],
        }

        for name, cls in (("Legacy 单层双塔", LegacyDualTowerRouter), ("V6 微专家 MoE", DualTowerTranRouter)):
            runs = [train_one(cls, env, args.steps, lr=args.lr, weight_decay=args.wd,
                              seed=42 + s, eval_every=args.eval_every) for s in range(args.seeds)]
            agg = {
                "name": name,
                "params": runs[0]["params"],
                "val_kl": statistics.mean(r["val_kl"] for r in runs),
                "val_hit1": statistics.mean(r["val_hit1"] for r in runs),
                "val_hit3": statistics.mean(r["val_hit3"] for r in runs),
                "val_mrr": statistics.mean(r["val_mrr"] for r in runs),
                "train_kl": statistics.mean(r["train_kl"] for r in runs),
                "train_hit1": statistics.mean(r["train_hit1"] for r in runs),
                "init_val_kl": statistics.mean(r["init_val_kl"] for r in runs),
                "best_val_kl": statistics.mean(r["best_val_kl"] for r in runs),
                "best_val_hit1": statistics.mean(r["best_val_hit1"] for r in runs),
                "ms_per_step": statistics.mean(r["ms_per_step"] for r in runs),
                "best_step": int(statistics.mean(r["best_step"] for r in runs)),
                "steps_to_half": int(statistics.mean(
                    [r["steps_to_half"] if r["steps_to_half"] is not None else args.steps for r in runs])),
                "elapsed_sec": statistics.mean(r["elapsed_sec"] for r in runs),
                "curve": runs[0]["curve"],
                "overfit_gap": round(statistics.mean(r["val_kl"] - r["train_kl"] for r in runs), 4),
            }
            print(fmt_row(name, agg, bge))
            mode_result["runs"].append(agg)

        mode_result["verdict"] = _verdict(mode_result["runs"][0], mode_result["runs"][1], bge)

        if args.residual:
            print("\n" + "-" * 96)
            print("【残差式路由】logits = 4·cos(q,m) + α·tower(q,m)，α 初始=0（起步等价 BGE）")
            print(_header())
            print("-" * 96)
            import functools
            for name, backbone in (("残差 + 单层", LegacyDualTowerRouter), ("残差 + MoE", DualTowerTranRouter)):
                cls = functools.partial(ResidualRouter, backbone)
                runs = [train_one(cls, env, args.steps, lr=args.lr, weight_decay=args.wd,
                                  seed=42 + sd, eval_every=args.eval_every) for sd in range(args.seeds)]
                agg = {
                    "name": name, "params": runs[0]["params"],
                    "val_kl": statistics.mean(r["val_kl"] for r in runs),
                    "val_hit1": statistics.mean(r["val_hit1"] for r in runs),
                    "val_hit3": statistics.mean(r["val_hit3"] for r in runs),
                    "val_mrr": statistics.mean(r["val_mrr"] for r in runs),
                    "train_kl": statistics.mean(r["train_kl"] for r in runs),
                    "init_val_kl": statistics.mean(r["init_val_kl"] for r in runs),
                    "best_val_kl": statistics.mean(r["best_val_kl"] for r in runs),
                    "best_val_hit1": statistics.mean(r["best_val_hit1"] for r in runs),
                    "best_step": int(statistics.mean(r["best_step"] for r in runs)),
                    "ms_per_step": statistics.mean(r["ms_per_step"] for r in runs),
                    "curve": runs[0]["curve"],
                }
                print(fmt_row(name, agg, bge))
                mode_result.setdefault("residual_runs", []).append(agg)
        report["label_modes"][mode] = mode_result

    if args.sweep:
        report["sweep"] = run_sweep(args)

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    for mode, data in report["label_modes"].items():
        print(f"[{mode}] {data['verdict']}")
    print(f"\n明细（含逐步曲线）已写入: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

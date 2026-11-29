"""
Tran-Transformer V6.1: 类脑实时监控面板后端 (Flask + Background Pipeline)
==========================================================================
数据源已从「10 条手写演示记忆」换成真实私有语料：
`C:\\Users\\OS\\Desktop\\chat_logs\\router_dataset`（阶段一挖矿 + Ollama 打标产出）
-> 1882 条唯一记忆里按「语义簇配额 + query 覆盖」选出 240 条入库。

后台线程依次运行：
  BGE 语料装载 -> 240 条记忆库构建 + 语义聚类 -> KL 蒸馏 -> 场景 A/B
  -> 双层惩罚 -> 遗忘衰减(10 轮) -> 赫布唤醒 -> 唤醒惯性(5 轮)
每个阶段（含每个遗忘回合）原子写入 live_state.json；主线程跑 Flask。

面板可观测项：
  memory_distribution  240 条真实记忆的概率 / 效用 / 休眠 / 唤醒次数
  utility_history      逐回合全库效用快照
  wake_events          赫布唤醒事件流
  expert_usage         MoE 各层专家门控均值
"""

import json
import os
import sys
import threading
import time
from typing import Any, Dict, List

# 必须在导入 tran_router_v4 / sentence_transformers 前确保镜像与代理设置生效
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("NO_PROXY", "hf-mirror.com,*.hf-mirror.com")

from flask import Flask, jsonify, render_template
import torch
import torch.nn as nn
import torch.nn.functional as F

from real_dataset import DEFAULT_DATA_DIR, build_real_environment as build_real_env
from tran_router_v4 import (
    TOPIC_NAMES,
    TOPIC_T_SEM_STATE,
    UTILITY_MAX,
    UTILITY_MIN,
    WAKE_THRESHOLD,
    DualTowerTranRouter,
    DynamicMemoryBank,
    device,
    dual_penalize,
    dual_temp_infer,
    set_seed,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(BASE_DIR, "live_state.json")
_STATE_LOCK = threading.Lock()

app = Flask(__name__, template_folder=BASE_DIR)

# ---- 语料与训练规模 ----
DATA_DIR = os.environ.get("ROUTER_DATA_DIR", DEFAULT_DATA_DIR)
LIBRARY_SIZE = int(os.environ.get("ROUTER_LIBRARY", "240"))
NUM_TRAIN = int(os.environ.get("ROUTER_TRAIN", "200"))
NUM_VAL = int(os.environ.get("ROUTER_VAL", "165"))
NUM_CLUSTERS = int(os.environ.get("ROUTER_CLUSTERS", "6"))
TOTAL_EPOCHS = int(os.environ.get("ROUTER_EPOCHS", "1200"))
# --toy：不读 router_dataset，用 10 条内置记忆（首次运行会下载 bge-small-zh ~95MB）
TOY_MODE = ("--toy" in sys.argv) or os.environ.get("ROUTER_TOY") == "1"
EPOCH_SLEEP = 0.015         # 让面板能看清蒸馏过程；真实训练不必等

# 面板上的短标签（完整主题名在窄列里会被截断），启动后由语义簇名覆盖
TOPIC_SHORT: Dict[int, str] = {}

MONITOR_STATE: Dict[str, Any] = {
    "stage": "初始化中",
    "device": str(device),
    "vram_mb": 0.0,
    "epoch": 0,
    "total_epochs": TOTAL_EPOCHS,
    "loss": None,
    "hit3": None,
    "test_query": "",
    "t_sem": 0.5,
    "t_sem_before": None,
    "t_ret": 0.1,
    "penalty_triggered": False,
    "penalty_summary": "尚未触发",
    "sampled_memories": [],
    "memory_distribution": [],
    "logs": [],
    "updated_at": "",
    # ---- V6.0 类脑可观测项 ----
    "brain_stage": "idle",
    "brain_round": 0,
    "brain_target": None,
    "brain_control": None,
    "brain_note": "",
    "think": False,
    "sleeping": 0,
    "wake_total": 0,
    "utility_history": [],
    "wake_events": [],
    "expert_usage": [],
    "params": 0,
    "params_legacy": 0,
    "library_size": 0,
    "distinct_memories": 0,
    "n_train": 0,
    "n_val": 0,
    "topics": {},
    "utility_range": [UTILITY_MIN, UTILITY_MAX],
    "wake_threshold": WAKE_THRESHOLD,
}


def _current_vram_mb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / 1024**2, 2)
    return 0.0


def append_log(message: str) -> None:
    timestamp = time.strftime("%H:%M:%S")
    MONITOR_STATE["logs"].append(f"[{timestamp}] {message}")
    if len(MONITOR_STATE["logs"]) > 120:
        MONITOR_STATE["logs"] = MONITOR_STATE["logs"][-120:]


def save_state(**updates: Any) -> None:
    """线程安全地更新状态并原子写入 live_state.json。"""
    with _STATE_LOCK:
        MONITOR_STATE.update(updates)
        MONITOR_STATE["vram_mb"] = _current_vram_mb()
        MONITOR_STATE["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        # 240 条 × 每回合全量快照，只留最近 25 轮，否则 JSON 会涨到几 MB
        MONITOR_STATE["utility_history"] = MONITOR_STATE["utility_history"][-25:]

        tmp_path = f"{STATE_FILE}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(MONITOR_STATE, f, ensure_ascii=False)
        os.replace(tmp_path, STATE_FILE)


def build_distribution_snapshot(
    bank: DynamicMemoryBank,
    probs: torch.Tensor | None = None,
    sampled_ids: List[int] | None = None,
    max_text: int = 130,
) -> List[Dict[str, Any]]:
    sampled_set = set(sampled_ids or [])
    prob_list = probs.tolist() if probs is not None else [0.0] * len(bank)
    snapshot: List[Dict[str, Any]] = []
    for idx, item in enumerate(bank.items):
        text = item.text if len(item.text) <= max_text else item.text[:max_text] + "…"
        snapshot.append(
            {
                "id": idx,
                "topic": TOPIC_NAMES.get(item.topic_id, str(item.topic_id)),
                "topic_short": TOPIC_SHORT.get(item.topic_id, str(item.topic_id)),
                "text": text,
                "prob": round(prob_list[idx] * 100, 2),
                "utility": round(item.utility, 3),
                "sampled": idx in sampled_set,
                "hits": item.hits,
                "wake_count": item.wake_count,
                "sleep_rounds": item.sleep_rounds,
                "peak_utility": round(item.peak_utility, 3),
                "sleeping": item.utility < WAKE_THRESHOLD,
            }
        )
    return snapshot


def brain_snapshot(bank: DynamicMemoryBank) -> Dict[str, Any]:
    return {
        "sleeping": bank.sleeping_count(),
        "wake_total": sum(i.wake_count for i in bank.items),
        "wake_events": bank.wake_events[-12:],
        "brain_round": bank.decay_rounds_done,
    }


def run_training_pipeline() -> None:
    """后台线程：装载真实语料 -> 蒸馏 -> 场景 A/B -> 惩罚 -> 遗忘 -> 唤醒。"""
    try:
        set_seed(42)
        append_log(f"V6.1 类脑引擎启动，运行设备: {device}")
        save_state(stage="读取真实私有语料...", brain_note=f"数据源 {DATA_DIR}")

        if TOY_MODE:
            from sentence_transformers import SentenceTransformer
            from tran_router_v4 import build_toy_environment

            append_log("玩具模式：10 条内置记忆，不需要 router_dataset")
            save_state(stage="加载 BGE-small-zh-v1.5 编码器（首次约 95MB）...")
            embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device=str(device))
            bank, train_queries, teacher_probs, test_query_text, test_vec = build_toy_environment(embed_model)
            TOPIC_SHORT.update({0: "爬虫", 1: "Python", 2: "架构", 3: "哲学"})
            st = {"distinct_memories_total": len(bank), "n_train": len(train_queries),
                  "n_val": 0, "cluster_pool": 0, "n_clusters_in_library": 4}
            env = None
        else:
            env = build_real_env(
                data_dir=DATA_DIR, library_size=LIBRARY_SIZE, num_train=NUM_TRAIN,
                num_val=NUM_VAL, n_clusters=NUM_CLUSTERS,
            )
            bank = env.bank
            st = env.stats
            test_query_text = env.test_query_text
            test_vec = env.test_query_vec
            train_queries = env.train_queries
            teacher_probs = env.train_teacher
            TOPIC_SHORT.update(env.topic_shorts)

        append_log(
            f"记忆库就绪：{len(bank)} 条（全量唯一 {st['distinct_memories_total']}），"
            f"训练 {st['n_train']} / 验证 {st['n_val']} 条真实 query"
        )
        append_log(
            f"语义簇 {len(TOPIC_NAMES)} 个: "
            + " | ".join(f"#{i} {n}" for i, n in sorted(TOPIC_NAMES.items()))
        )
        save_state(
            stage="构建记忆库与语义簇完成",
            test_query=test_query_text,
            memory_distribution=build_distribution_snapshot(bank),
            library_size=len(bank),
            distinct_memories=st["distinct_memories_total"],
            n_train=st["n_train"],
            n_val=st["n_val"],
            topics={str(k): TOPIC_NAMES[k] for k in sorted(TOPIC_NAMES)},
        )

        router = DualTowerTranRouter(input_dim=bank.embed_dim, proj_dim=128,
                                     logit_scale=8.0, n_experts=2).to(device)
        n_params = sum(p.numel() for p in router.parameters())
        from tran_router_v4 import LegacyDualTowerRouter
        n_legacy = sum(p.numel() for p in LegacyDualTowerRouter(input_dim=bank.embed_dim).parameters())
        append_log(f"V6.1 微专家 MoE 双塔就位：{n_params:,} 参数（单层双塔 {n_legacy:,}，"
                   f"{n_params / n_legacy:.1f}×）")
        save_state(params=n_params, params_legacy=n_legacy)

        optimizer = torch.optim.AdamW(router.parameters(), lr=3e-3, weight_decay=1e-2)
        kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
        memory_matrix = bank.get_matrix()
        teacher_top3 = teacher_probs.topk(3, dim=-1).indices

        # ---------------- 阶段 2：KL 蒸馏 ----------------
        router.train()
        append_log(f"开始 KL 蒸馏（{TOTAL_EPOCHS} 步，{st['n_train']} 条真实 query，240 类全库 softmax）...")
        for epoch in range(1, TOTAL_EPOCHS + 1):
            optimizer.zero_grad(set_to_none=True)
            logits = router(train_queries, memory_matrix)
            loss = kl_loss_fn(F.log_softmax(logits, dim=-1), teacher_probs)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                # 向量化：一次 argmax 比对整批，避免 200 次 kernel 同步
                hit3 = (logits.argmax(dim=-1).unsqueeze(-1) == teacher_top3).any(dim=-1).float().mean().item()

            if epoch == 1 or epoch % 100 == 0 or epoch == TOTAL_EPOCHS:
                append_log(f"[蒸馏] step {epoch:4d}/{TOTAL_EPOCHS} | KL = {loss.item():.5f} | 训练集 gold@1 = {hit3:.3f}")

            if epoch % 25 == 0 or epoch == TOTAL_EPOCHS:
                save_state(
                    stage="KL 散度蒸馏训练中",
                    epoch=epoch,
                    loss=round(loss.item(), 5),
                    hit3=round(hit3, 3),
                    expert_usage=router.expert_usage(),
                )
                time.sleep(EPOCH_SLEEP)

        append_log(f"蒸馏完成 | 最终 KL = {MONITOR_STATE['loss']:.6f} | 专家分工 {router.expert_usage()}")

        # ---------------- 阶段 3：场景 A ----------------
        sampled_a, probs_a, _ = dual_temp_infer(
            router, test_vec, bank, T_sem=0.1, T_ret=0.1, num_samples=3
        )
        append_log(f"[场景 A 严谨模式] T_sem=0.10, T_ret=0.10 -> 抽中 ID {sampled_a}")
        save_state(
            stage="场景 A：严谨模式抽样完成",
            t_sem=0.1,
            t_ret=0.1,
            sampled_memories=[
                {"id": i, "prob": round(probs_a[i].item() * 100, 2), "text": bank.items[i].text}
                for i in sampled_a
            ],
            memory_distribution=build_distribution_snapshot(bank, probs_a, sampled_a),
            utility_history=bank.utility_history,
        )
        time.sleep(1.2)

        test_topic_id = int(bank.items[sampled_a[0]].topic_id)
        TOPIC_T_SEM_STATE.setdefault(test_topic_id, 0.5)

        # ---------------- 阶段 4：场景 B ----------------
        TOPIC_T_SEM_STATE[test_topic_id] = 0.9
        t_sem_b = 0.9
        t_ret_b = 0.9
        sampled_b, probs_b, rewritten_b = dual_temp_infer(
            router, test_vec, bank, T_sem=t_sem_b, T_ret=t_ret_b, num_samples=3
        )
        append_log(f"[场景 B 发散模式] T_sem={t_sem_b:.2f}, T_ret={t_ret_b:.2f} -> 抽中 ID {sampled_b}")
        save_state(
            stage="场景 B：发散模式抽样完成（等待反馈）",
            t_sem=t_sem_b,
            t_ret=t_ret_b,
            sampled_memories=[
                {"id": i, "prob": round(probs_b[i].item() * 100, 2), "text": bank.items[i].text}
                for i in sampled_b
            ],
            memory_distribution=build_distribution_snapshot(bank, probs_b, sampled_b),
        )
        time.sleep(2.0)

        # ---------------- 阶段 5：双层惩罚 ----------------
        rl_optimizer = torch.optim.SGD(router.parameters(), lr=5e-2)
        penalty_info = dual_penalize(
            router=router, optimizer=rl_optimizer, topic_id=test_topic_id,
            rewritten_queries=rewritten_b, bank=bank, selected_memory_indices=sampled_b,
            reward=-1.0, T_ret=t_ret_b, t_sem_step=0.35, utility_lr=0.8,
        )
        updated_t_sem = penalty_info["new_t_sem"]
        append_log(
            f"[惩罚触发] reward=-1.0 | T_sem {penalty_info['old_t_sem']:.2f} -> {updated_t_sem:.2f} | "
            f"记忆 {sampled_b} 效用 -0.80 | ||ΔW||₂={penalty_info['weight_delta_l2']:.4f}"
        )
        save_state(
            stage="已触发双层惩罚，记忆被打入沉睡区",
            t_sem=updated_t_sem,
            t_sem_before=penalty_info["old_t_sem"],
            penalty_triggered=True,
            penalty_summary=(
                f"T_sem {penalty_info['old_t_sem']:.2f} -> {updated_t_sem:.2f} | 记忆 {sampled_b} 效用 -0.80"
            ),
            memory_distribution=build_distribution_snapshot(bank, probs_b, sampled_b),
            **brain_snapshot(bank),
            utility_history=bank.utility_history,
            expert_usage=router.expert_usage(),
        )
        time.sleep(1.6)

        # ---------------- 阶段 6：惩罚后复测 ----------------
        sampled_after, probs_after, _ = dual_temp_infer(
            router, test_vec, bank, T_sem=updated_t_sem, T_ret=t_ret_b, num_samples=3
        )
        before_sum = sum(probs_b[i].item() for i in sampled_b) * 100
        after_sum = sum(probs_after[i].item() for i in sampled_b) * 100
        append_log(
            f"[惩罚后复测] T_sem={updated_t_sem:.2f} | 原抽中记忆 {sampled_b} 总概率: "
            f"{before_sum:.2f}% -> {after_sum:.2f}% | 新抽中 ID {sampled_after}"
        )
        save_state(
            stage="双层惩罚复测完成，进入类脑遗忘阶段",
            sampled_memories=[
                {"id": i, "prob": round(probs_after[i].item() * 100, 2), "text": bank.items[i].text}
                for i in sampled_after
            ],
            memory_distribution=build_distribution_snapshot(bank, probs_after, sampled_after),
        )
        time.sleep(1.4)

        # ---------------- 阶段 7：类脑遗忘 + 赫布唤醒 ----------------
        target = sampled_b[0]
        control = next((i for i in range(len(bank)) if i != target and bank.items[i].utility < -0.1), None)
        append_log(f"[类脑] 目标记忆 ID {target}，对照记忆 ID {control}")

        # 7.1 深睡：连续差评把目标压进沉睡区
        save_state(
            stage="类脑阶段 1/3：连续差评，打入深睡区",
            brain_stage="deep_sleep", think=False,
            brain_target=target, brain_control=control,
            brain_note="连续 2 次差评 -> utility 触及下界 -2.0",
        )
        for k in range(2):
            bank.update_utility([target], delta=-1.0)
            append_log(f"[深睡] 第 {k + 1} 次差评 -> ID {target} utility = {bank.items[target].utility:+.2f}")
            save_state(
                memory_distribution=build_distribution_snapshot(bank, probs_after, sampled_after),
                **brain_snapshot(bank), utility_history=bank.utility_history,
            )
            time.sleep(0.4)

        # 7.2 遗忘：10 个回合
        save_state(stage="类脑阶段 2/3：时间衰减（遗忘）中", brain_stage="decay",
                   brain_note="每回合 utility 向 0 收敛 0.10")
        for r in range(1, 11):
            bank.decay_utilities(decay_rate=0.1)
            append_log(
                f"[遗忘] round {r:2d} | ID {target} = {bank.items[target].utility:+.2f}"
                + (f" | 对照 ID {control} = {bank.items[control].utility:+.2f}" if control is not None else "")
            )
            save_state(
                memory_distribution=build_distribution_snapshot(bank, probs_after, sampled_after),
                **brain_snapshot(bank), utility_history=bank.utility_history,
            )
            time.sleep(0.28)

        # 7.3 唤醒
        save_state(stage="类脑阶段 3/3：赫布唤醒", brain_stage="wake", think=True,
                   brain_note="被高温采样偶然捞中 + 强模型判定极其有用 (delta=+1.0)")
        before_wake = bank.items[target].utility
        events = bank.update_utility([target], delta=1.0)
        append_log(
            f"⚡ [赫布唤醒] ID {target}: {before_wake:+.2f} -> {bank.items[target].utility:+.2f} "
            f"(沉睡 {events[0]['round'] if events else 0} 回合)"
        )
        # 刻意保留 think=True：前端 1.5s 轮询一次，立刻置 False 会让脉冲高亮永远渲染不到
        save_state(
            stage="赫布唤醒完成，效用已刻入",
            memory_distribution=build_distribution_snapshot(bank, probs_after, sampled_after),
            **brain_snapshot(bank), utility_history=bank.utility_history,
        )
        time.sleep(2.4)
        save_state(stage="观察唤醒记忆的惯性", think=False)

        # 7.4 唤醒后的惯性：继续遗忘 5 轮，对比对照组
        for r in range(1, 6):
            bank.decay_utilities(decay_rate=0.1)
            append_log(
                f"[惯性] round {r} | 唤醒记忆 ID {target} = {bank.items[target].utility:+.2f}"
                + (f" | 对照 ID {control} = {bank.items[control].utility:+.2f}" if control is not None else "")
            )
            save_state(
                memory_distribution=build_distribution_snapshot(bank, probs_after, sampled_after),
                **brain_snapshot(bank), utility_history=bank.utility_history,
            )
            time.sleep(0.28)

        ctrl_txt = f"{bank.items[control].utility:+.2f}" if control is not None else "n/a"
        append_log(f"[类脑完成] 唤醒记忆 {bank.items[target].utility:+.2f}（肌肉记忆）vs 对照 {ctrl_txt}（彻底遗忘）")
        save_state(
            stage="V6.1 类脑全流程完成",
            brain_stage="done",
            brain_note=f"目标记忆 {bank.items[target].utility:+.2f}，对照 {ctrl_txt}",
            memory_distribution=build_distribution_snapshot(bank, probs_after, sampled_after),
            **brain_snapshot(bank), utility_history=bank.utility_history,
            expert_usage=router.expert_usage(),
        )
    except Exception as exc:                                     # noqa: BLE001
        import traceback

        append_log(f"[ERROR] 后台训练异常: {exc}")
        traceback.print_exc()
        save_state(stage=f"运行异常: {exc}")


def _port() -> int:
    for i, arg in enumerate(sys.argv):
        if arg == "--port" and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if arg.startswith("--port="):
            return int(arg.split("=", 1)[1])
    return int(os.environ.get("PORT", "5000"))


@app.route("/")
def index() -> str:
    return render_template("dashboard.html")


@app.route("/api/state")
def api_state():
    with _STATE_LOCK:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return jsonify(json.load(f))
        return jsonify(MONITOR_STATE)


if __name__ == "__main__":
    port = _port()
    save_state(stage="等待后台线程启动...")
    worker = threading.Thread(target=run_training_pipeline, daemon=True)
    worker.start()

    print(f"Tran-Transformer V6.1 类脑监控面板已启动：http://127.0.0.1:{port}")
    print(f"数据源: {DATA_DIR} | 记忆库 {LIBRARY_SIZE} 条 | 蒸馏 {TOTAL_EPOCHS} 步")
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)

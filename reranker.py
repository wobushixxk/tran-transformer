"""
Local-RAG-Reranker
==================
一个不训练、不联网推理、单文件就能跑的本地记忆重排器。

解决传统 RAG 的两个硬伤：
1. 库里没有的东西也硬凑三条给你（幻觉）→ 拒答门控。
2. 分不清过时的旧方案和当前的新方案      → 效用重排 + 遗忘衰减。

设计取舍：
- 语义分只来自冻结的 BGE，绝不微调，保证表征空间不被小数据带偏；
- 效用不是"加分项"而是"调制系数"，避免一条无关记忆靠刷赞盖过真正相关的记忆；
- 只有文本、向量、效用、时间戳四样东西落 JSON，没有数据库、没有服务。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("NO_PROXY", "hf-mirror.com,*.hf-mirror.com")

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
UTILITY_BOUNDS: Tuple[float, float] = (-2.0, 2.0)


@dataclass
class MemoryRecord:
    """一条持久化记忆。字段刻意少，方便直接读 JSON 排错。"""

    id: str
    text: str
    vector: List[float]
    utility: float = 0.0
    updated_at: float = 0.0


class MemoryReranker:
    """
    冻结 BGE + 拒答门控 + 效用调制 + JSON 持久化。

    参数
    ----
    store_path        : JSON 落盘路径
    model_name        : 编码模型，默认 bge-small-zh-v1.5（512 维）
    reject_threshold  : 拒答阈值。库内最高余弦低于它就返回空列表
    utility_alpha     : 效用调制强度，0 表示完全忽略反馈，0.2 表示最多 ±20%
    decay_rate        : 每次反馈时，未被命中的记忆效用向 0 收敛的步长
    utility_bounds    : 效用上下界，防止无限刷分永久霸榜
    """

    def __init__(
        self,
        store_path: str | Path = "memory_store.json",
        model_name: str = DEFAULT_MODEL,
        reject_threshold: float = 0.45,
        utility_alpha: float = 0.15,
        decay_rate: float = 0.02,
        utility_bounds: Tuple[float, float] = UTILITY_BOUNDS,
        device: Optional[str] = None,
        local_files_only: bool = True,
    ) -> None:
        self.store_path = Path(store_path)
        self.reject_threshold = float(reject_threshold)
        self.utility_alpha = max(0.0, float(utility_alpha))
        self.decay_rate = max(0.0, float(decay_rate))
        self.utility_min, self.utility_max = utility_bounds
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder = self._load_encoder(model_name, local_files_only)
        self.records: List[MemoryRecord] = []
        self._id_to_idx: Dict[str, int] = {}
        self.memory_matrix: Optional[torch.Tensor] = None
        self.load()

    # ------------------------------------------------------------------ 模型
    def _load_encoder(self, model_name: str, local_files_only: bool) -> SentenceTransformer:
        """
        先只读本地缓存，失败再联网。

        默认不联网的原因很实际：模型缓存过之后，每次启动都去请求 Hub 反而会被限流
        （hf-mirror 会直接 429 并让启动卡十几秒），一个本地工具没必要这样。
        """
        attempts = [local_files_only, False] if local_files_only else [False]
        last_err: Optional[Exception] = None
        for offline in attempts:
            try:
                return SentenceTransformer(model_name, device=self.device, local_files_only=offline)
            except TypeError:                     # 老版本 ST 没有这个参数
                return SentenceTransformer(model_name, device=self.device)
            except Exception as exc:              # noqa: BLE001
                last_err = exc
        raise RuntimeError(
            f"加载编码模型失败：{model_name}\n"
            f"首次使用需要联网下载（约 95MB），或手动放到 HF 缓存目录。\n"
            f"最后错误：{last_err}"
        ) from last_err

    # -------------------------------------------------------------- 内部工具
    def _clamp_utility(self, value: float) -> float:
        return max(self.utility_min, min(self.utility_max, float(value)))

    def _utility_factor(self, utility: float) -> float:
        """
        效用 → 乘性系数，落在 [1-alpha, 1+alpha]。

        为什么用乘法不用加法：加法会出人命。实测过一条 cos=0.42 的无关记忆，
        被刷到 utility=+2.0 之后，靠 +0.4 的加成反超了 cos=0.80 的正确记忆。
        乘法把效用限制在相对幅度内 —— 再高的效用也翻不过语义差距。
        """
        span = max(abs(self.utility_min), abs(self.utility_max), 1e-6)
        norm = max(-1.0, min(1.0, float(utility) / span))
        return 1.0 + self.utility_alpha * norm

    def _encode(self, texts: Sequence[str]) -> torch.Tensor:
        emb = self.encoder.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        return emb.detach().to(dtype=torch.float32, device=self.device)

    # ---------------------------------------------------------------- 持久化
    def load(self) -> None:
        if not self.store_path.exists():
            self.records, self._id_to_idx, self.memory_matrix = [], {}, None
            return
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.records = [MemoryRecord(**item) for item in raw.get("records", [])]
        self._id_to_idx = {r.id: i for i, r in enumerate(self.records)}
        self.memory_matrix = (
            torch.tensor([r.vector for r in self.records], dtype=torch.float32, device=self.device)
            if self.records
            else None
        )

    def save(self) -> None:
        """先写临时文件再原子替换，写到一半断电也不会留下半截 JSON。"""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        payload = {"records": [asdict(r) for r in self.records]}
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.store_path)

    # ---------------------------------------------------------------- 写入
    def add(
        self,
        text: str,
        memory_id: Optional[str] = None,
        utility: float = 0.0,
        supersedes: Optional[str] = None,
    ) -> str:
        """
        写入一条记忆，可顺手淘汰它替代的旧记忆。

        supersedes 用来解决"新方案上线，旧方案还挂在库里抢召回"：
        旧记忆会被直接压到效用下界，后续召回基本沉底（但不删除，留作审计）。
        """
        if not text or not text.strip():
            raise ValueError("记忆文本不能为空")
        mid = memory_id or f"mem_{int(time.time() * 1000)}_{len(self.records)}"
        if mid in self._id_to_idx:
            raise ValueError(f"记忆 ID 已存在: {mid}")

        vec = self._encode([text])
        rec = MemoryRecord(
            id=mid,
            text=text.strip(),
            vector=vec.squeeze(0).cpu().tolist(),
            utility=self._clamp_utility(utility),
            updated_at=time.time(),
        )
        self._id_to_idx[mid] = len(self.records)
        self.records.append(rec)
        self.memory_matrix = vec if self.memory_matrix is None else torch.cat([self.memory_matrix, vec], dim=0)

        if supersedes:
            self.deprecate(supersedes)
        self.save()
        return mid

    def deprecate(self, memory_id: str) -> float:
        """把一条记忆标记为过时：效用压到下界，排序时自然沉底。"""
        if memory_id not in self._id_to_idx:
            raise KeyError(f"未找到记忆 ID: {memory_id}")
        rec = self.records[self._id_to_idx[memory_id]]
        rec.utility = self.utility_min
        rec.updated_at = time.time()
        self.save()
        return rec.utility

    def remove(self, memory_id: str) -> None:
        """物理删除（一般用 deprecate 就够，这个用于确定不再需要的条目）。"""
        if memory_id not in self._id_to_idx:
            raise KeyError(f"未找到记忆 ID: {memory_id}")
        idx = self._id_to_idx[memory_id]
        self.records.pop(idx)
        if self.memory_matrix is not None:
            keep = torch.ones(self.memory_matrix.shape[0], dtype=torch.bool, device=self.device)
            keep[idx] = False
            self.memory_matrix = self.memory_matrix[keep] if bool(keep.any()) else None
        self._id_to_idx = {r.id: i for i, r in enumerate(self.records)}
        self.save()

    # ---------------------------------------------------------------- 检索
    def search(
        self,
        query: str,
        top_k: int = 3,
        explore: bool = False,
        temperature: float = 0.3,
    ) -> List[Dict[str, Any]]:
        """
        检索并重排。

        返回空列表 = 拒答（库内没有足够相关的东西），调用方据此让模型说"不知道"。
        explore=True 时按温度做一次多项式采样，用于"偶尔想点别的"的场景。
        """
        if not query or not query.strip() or self.memory_matrix is None:
            return []

        q_vec = self._encode([query]).squeeze(0)
        cos = self.memory_matrix @ q_vec                      # (N,)

        # 门控看的是原始余弦，而不是加了效用的分数：
        # 否则一条被刷赞的无关记忆会把整体最高分抬过阈值，门控等于失效。
        if float(cos.max().item()) < self.reject_threshold:
            return []

        util = torch.tensor([r.utility for r in self.records], dtype=torch.float32, device=self.device)
        factors = torch.tensor([self._utility_factor(u) for u in util.tolist()],
                               dtype=torch.float32, device=self.device)
        score = cos * factors

        k = max(1, min(int(top_k), len(self.records)))
        if explore:
            probs = F.softmax(score / max(float(temperature), 1e-4), dim=-1)
            picked = torch.multinomial(probs, num_samples=k, replacement=False).tolist()
        else:
            picked = torch.topk(score, k=k).indices.tolist()

        return [
            {
                "id": self.records[i].id,
                "text": self.records[i].text,
                "cos": round(float(cos[i].item()), 4),
                "utility": round(self.records[i].utility, 4),
                "score": round(float(score[i].item()), 4),
            }
            for i in picked
        ]

    # ---------------------------------------------------------------- 反馈
    def feedback(self, memory_id: str, reward: float) -> float:
        """
        按使用结果更新效用：正反馈加，负反馈减，落界在 [-2, 2]。

        沉睡记忆（utility < -0.5）吃到正反馈时按 0.2·旧值 + 3·奖励 重算，
        模拟"一条快被忘掉的旧笔记突然派上大用场"。注意不能写成 utility*3，
        那对负值是二次惩罚，越唤醒睡得越死。
        """
        if memory_id not in self._id_to_idx:
            raise KeyError(f"未找到记忆 ID: {memory_id}")
        rec = self.records[self._id_to_idx[memory_id]]
        old = rec.utility
        if old < -0.5 and reward > 0:
            new = old * 0.2 + float(reward) * 3.0
        else:
            new = old + float(reward)
        rec.utility = self._clamp_utility(new)
        rec.updated_at = time.time()
        self.decay(exclude_id=memory_id)
        self.save()
        return rec.utility

    def decay(self, exclude_id: Optional[str] = None) -> None:
        """
        遗忘：未被命中的记忆效用向 0 收敛。

        步长取 min(decay_rate, |utility|)，保证只逼近不越过 —— 否则一条 +0.02 的
        正面记忆会被减成 -0.03，平白变成"负资产"。
        """
        for rec in self.records:
            if rec.id == exclude_id or rec.utility == 0.0:
                continue
            step = min(self.decay_rate, abs(rec.utility))
            rec.utility += step if rec.utility < 0 else -step

    # ---------------------------------------------------------------- 观测
    def stats(self) -> Dict[str, Any]:
        utils = [r.utility for r in self.records]
        return {
            "count": len(self.records),
            "dim": int(self.memory_matrix.shape[1]) if self.memory_matrix is not None else 0,
            "device": self.device,
            "reject_threshold": self.reject_threshold,
            "utility_alpha": self.utility_alpha,
            "utility_mean": round(sum(utils) / len(utils), 4) if utils else 0.0,
            "deprecated": sum(1 for u in utils if u <= self.utility_min + 1e-9),
        }


# ==============================================================================
# 自测：python reranker.py
# 四件事：库外拒答 / 新旧方案排序 / 效用不能越过语义 / 重启后状态还在
# ==============================================================================
def run_self_test() -> None:
    store = Path(__file__).resolve().parent / "test_memory_store.json"
    store.unlink(missing_ok=True)

    rk = MemoryReranker(store_path=store, reject_threshold=0.45, utility_alpha=0.2)
    print(f"[初始化] 设备={rk.device} | 阈值={rk.reject_threshold} | 效用调制=±{rk.utility_alpha:.0%}")

    rk.add("Playwright 报 SSL 错误时，使用旧版参数 ignoreHTTPSErrors=True（已废弃写法）。", memory_id="old_fix")
    rk.add("Playwright 报 SSL 错误时，在 browser.new_context(ignore_https_errors=True) 中忽略证书。",
           memory_id="new_fix", supersedes="old_fix")
    rk.add("Python 工程中推荐用 dataclass 管理配置结构。", memory_id="py_tip")
    print(f"[入库] {rk.stats()}")

    # 1) 拒答门控：库里连"宋"字都没有，不许硬凑
    oos = rk.search("为什么宋太祖要杯酒释兵权？", top_k=3)
    print(f"\n[测试 1 · 拒答门控] 库外问题返回 {len(oos)} 条（期望 0）")
    assert oos == [], f"库外问题不该返回结果，实际：{oos}"

    # 2) 新旧方案：新写法语义更贴，旧写法被 supersedes 压到下界
    q = "我的 Playwright 报 SSL 证书错误了怎么忽略？"
    hits = rk.search(q, top_k=3)
    print("\n[测试 2 · 新旧方案排序]")
    for h in hits:
        print(f"  {h['id']:8s} cos={h['cos']:.4f} util={h['utility']:+.2f} score={h['score']:.4f} | {h['text'][:34]}")
    assert hits[0]["id"] == "new_fix", f"新方案应排第一，实际：{hits[0]['id']}"
    assert rk.records[rk._id_to_idx["old_fix"]].utility == rk.utility_min, "旧方案应被压到效用下界"

    # 3) 效用不能越过语义：把无关记忆刷满，也不许它反超相关记忆
    rk.feedback("py_tip", reward=+50.0)
    assert rk.records[rk._id_to_idx["py_tip"]].utility == rk.utility_max, "效用应被截断在上界"
    rk.feedback("new_fix", reward=+0.5)
    order = [h["id"] for h in rk.search(q, top_k=3)]
    print(f"\n[测试 3 · 刷分也无效应] 无关记忆刷满后的排序：{order}")
    assert order[0] == "new_fix", f"刷分后 new_fix 仍应第一，实际：{order}"
    assert order[-1] == "py_tip", f"无关记忆应垫底，实际：{order}"

    # 4) 持久化：换一个实例重新读盘，状态与向量矩阵都得在
    reloaded = MemoryReranker(store_path=store, reject_threshold=0.45, utility_alpha=0.2)
    assert tuple(reloaded.memory_matrix.shape) == (3, 512), "重载后应恢复 3×512 记忆矩阵"
    assert reloaded.search(q, top_k=1)[0]["id"] == "new_fix", "重载后排序应保持一致"
    print(f"\n[测试 4 · 持久化] 重载 {reloaded.stats()['count']} 条，矩阵 {tuple(reloaded.memory_matrix.shape)}，排序一致")

    # 5) 遗忘不反号：正面记忆衰减到底应停在 0，不能变负
    reloaded.feedback("py_tip", reward=-4.0)
    reloaded.records[reloaded._id_to_idx["py_tip"]].utility = 0.02
    for _ in range(100):
        reloaded.decay()
    assert abs(reloaded.records[reloaded._id_to_idx["py_tip"]].utility) < 1e-9, "衰减应精确收敛到 0，不得反号"
    print("[测试 5 · 遗忘衰减] 100 轮后效用 = 0.0000，未反号")

    store.unlink(missing_ok=True)
    print("\n[ALL PASSED] 拒答 / 新旧淘汰 / 效用不越权 / 持久化 / 遗忘，全部通过。")


if __name__ == "__main__":
    run_self_test()

"""
Tran-Transformer V6.1: 真实私有语料桥接层
==========================================
把 `router_dataset/`（阶段一 auto_data_agent.py 挖出来的真实语料）接进类脑路由系统。

为什么要单独一层：
1. 原始数据是 704 query × 10 候选，但候选高度重叠（1882 条唯一记忆），
   直接当记忆库会出现大量重复向量；这里先去重，再用「贪心覆盖」挑 240 条，
   保证尽量多的 query 在库内既有正例、又有负例（否则一条 query 只剩 1 个候选，等于没得学）。
2. teacher_probs 只覆盖每条 query 自己的 10 个候选，落库后必须在库内重新归一化，
   否则 KL 的 target 之和 < 1，训练目标本身就是错的。
3. 真实语料没有人工主题标签，这里对记忆向量做余弦 k-means，自动切出 N 个语义簇，
   簇名用簇内高频中文 bigram 拼（不引入 jieba，避免多一个依赖）。

对外只暴露两件事：
    load_router_dataset()  -> 原始 bundle（向量 / teacher / 文本）
    build_real_environment() -> DynamicMemoryBank + 训练/验证张量 + 主题簇
"""

from __future__ import annotations

import collections
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tran_router_v4 import TOPIC_NAMES, TOPIC_T_SEM_STATE, DynamicMemoryBank, device

DEFAULT_DATA_DIR = r"C:\Users\OS\Desktop\chat_logs\router_dataset"

# 中文 bigram 里没信息量的组合，簇名会脏，先滤掉
_STOP_BIGRAMS = {
    "的是", "是我", "是的", "了这", "这个", "那个", "我们", "你们", "他们",
    "可以", "没有", "什么", "怎么", "如果", "因为", "所以", "但是", "然后",
    "一个", "一下", "现在", "就是", "不是", "还是", "已经", "需要", "这里",
    "我先", "先看", "看看", "两份", "文件", "结构", "内容", "决定", "方案",
    "进行", "原因", "主要", "介绍", "下面", "回答", "问题", "情况", "可能",
    "这种", "如果", "以及", "通过", "对于", "由于", "因此", "同时", "而且",
}
# 只要 bigram 里含这些字符就丢弃："机的""应的""要的" 这类碎片没有命名价值
_BAD_CHARS = set("的了是我你他她它在有和就都也很太这那个一不没")


# ==============================================================================
# 1. 原始数据加载
# ==============================================================================
@dataclass
class RouterDataset:
    """`router_dataset/` 的只读视图。"""
    data_dir: Path
    query_vecs: torch.Tensor          # [N, D]
    mem_vecs: torch.Tensor            # [N, K, D]
    teacher: torch.Tensor             # [N, K]
    queries: List[str]
    cands: List[List[Dict[str, Any]]]  # 每条 query 的 K 个候选（text / bge_cos / llm / prob）
    meta: Dict[str, Any]

    @property
    def dim(self) -> int:
        return int(self.query_vecs.shape[1])

    @property
    def n_queries(self) -> int:
        return len(self.queries)


def load_router_dataset(data_dir: str | Path = DEFAULT_DATA_DIR) -> RouterDataset:
    d = Path(data_dir)
    if not (d / "all_query_vecs.pt").exists():
        raise FileNotFoundError(
            f"找不到 {d / 'all_query_vecs.pt'}。\n"
            f"请先跑阶段一：python C:\\Users\\OS\\Desktop\\chat_logs\\auto_data_agent.py"
        )
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    ds = RouterDataset(
        data_dir=d,
        query_vecs=torch.load(d / "all_query_vecs.pt", map_location="cpu").float(),
        mem_vecs=torch.load(d / "all_memory_vecs.pt", map_location="cpu").float(),
        teacher=torch.load(d / "all_teacher_probs.pt", map_location="cpu").float(),
        queries=meta["queries"],
        cands=meta["candidates"],
        meta=meta,
    )
    n = min(ds.query_vecs.shape[0], len(ds.queries), len(ds.cands))
    ds.query_vecs = ds.query_vecs[:n]
    ds.mem_vecs = ds.mem_vecs[:n]
    ds.teacher = ds.teacher[:n]
    ds.queries = ds.queries[:n]
    ds.cands = ds.cands[:n]
    return ds


# ==============================================================================
# 2. 记忆库选样（贪心覆盖）
# ==============================================================================
def _mem_key(text: str, n: int = 100) -> str:
    """去重键：取前 n 个字符（候选文本开头重复度很高，够用且便宜）。"""
    return re.sub(r"\s+", "", text)[:n]


@dataclass
class LibraryPlan:
    mem_keys: List[str]                       # 选中的唯一记忆键（有序）
    mem_texts: List[str]                      # 对应原文
    mem_positions: List[Tuple[int, int]]      # 每条记忆首现位置 (query_id, 候选序号)，用于精确取向量
    key_to_idx: Dict[str, int]
    coverage: Dict[str, int] = field(default_factory=dict)


def build_library(
    ds: RouterDataset,
    size: int = 240,
    diversity_clusters: int = 12,
    pool_per_cluster: int = 40,
    seed: int = 0,
) -> LibraryPlan:
    """
    两步选样，解决「纯分数排序」和「纯贪心覆盖」各自的病：

    病 1（纯分数 top-K）：高分记忆集中在少数 query，库容被浪费，大部分 query 只剩一个候选。
    病 2（纯贪心覆盖）：会疯狂偏爱「被很多 query 复用」的记忆，实测选出来清一色农业养殖语料，
                        记忆库主题彻底崩塌（面板上 6 个簇全是同一类内容）。

    所以先按语义聚类做配额（保多样性），再在配额池内做贪心覆盖（保 query 可学）。
    """
    # ---------- 唯一记忆 + 首现位置 + 出现次数 + query 内最高分 ----------
    occ: Dict[str, Dict[int, float]] = {}      # mem_key -> {qid: llm}
    text_of: Dict[str, str] = {}
    theta_of: Dict[str, Tuple[int, int]] = {}

    for qi, cands in enumerate(ds.cands):
        for ki, c in enumerate(cands):
            k = _mem_key(c["text"])
            if not k:
                continue
            text_of.setdefault(k, c["text"])
            theta_of.setdefault(k, (qi, ki))
            slot = occ.setdefault(k, {})
            slot[qi] = max(slot.get(qi, -1.0), float(c.get("llm") or 0.0))

    keys = list(occ.keys())
    if not keys:
        raise ValueError("语料里没有可用记忆文本")

    # ---------- 每条 query 的正例集合（该 query 内 llm 并列最高的记忆） ----------
    pos_keys: Dict[int, set] = {}
    for k, per_q in occ.items():
        for qi, llm in per_q.items():
            best = pos_keys.get(qi)
            if best is None:
                pos_keys[qi] = {k}
            else:
                cur = max(occ[x].get(qi, -1.0) for x in best)
                if llm > cur:
                    pos_keys[qi] = {k}
                elif llm == cur:
                    best.add(k)

    # ---------- 第一步：语义簇配额，保证记忆库不塌成单一主题 ----------
    vecs = torch.stack([ds.mem_vecs[theta_of[k]].float() for k in keys])
    labels, _, _ = cluster_memories(vecs, [text_of[k] for k in keys],
                                   k=diversity_clusters, seed=seed)
    by_cluster: Dict[int, List[str]] = collections.defaultdict(list)
    for k, cid in zip(keys, labels):
        by_cluster[cid].append(k)
    for cid in by_cluster:
        by_cluster[cid].sort(
            key=lambda k: (-max(occ[k].values()), -len(occ[k]), -len(text_of[k]))
        )

    pool: List[str] = []
    for cid in range(max(by_cluster) + 1 if by_cluster else 0):
        pool.extend(by_cluster[cid][:pool_per_cluster])
    pool_set = set(pool)

    # ---------- 第二步：池内贪心覆盖（让尽量多的 query 在库内既有正例也有负例） ----------
    selected: List[str] = []
    chosen: set[str] = set()
    pos_hit: set[int] = set()
    cand_cnt: collections.Counter = collections.Counter()

    for _ in range(min(size, len(pool))):
        best_key, best_gain = None, -1.0
        for k in pool:
            if k in chosen:
                continue
            gain = 0.0
            for qi in occ[k]:
                if qi not in pos_hit and k in pos_keys.get(qi, ()):
                    gain += 3.0                       # 让一条 query 首次具备正例
                elif qi in pos_hit and cand_cnt[qi] < 2:
                    gain += 2.0                       # 让已有正例的 query 拿到第一个负例
                elif cand_cnt[qi] < 3:
                    gain += 0.2
            if gain > best_gain:
                best_gain, best_key = gain, k
        if best_key is None:
            break
        chosen.add(best_key)
        selected.append(best_key)
        for qi in occ[best_key]:
            cand_cnt[qi] += 1
            if best_key in pos_keys.get(qi, ()):
                pos_hit.add(qi)

    key_to_idx = {k: i for i, k in enumerate(selected)}
    coverage = {
        "memories": len(selected),
        "distinct_memories_total": len(occ),
        "cluster_pool": len(pool),
        "n_clusters_in_library": len({labels[keys.index(k)] for k in selected}) if selected else 0,
        "queries_with_candidates": len(cand_cnt),
        "queries_with_positive": len(pos_hit),
        "queries_with_pos_and_neg": sum(1 for q in pos_hit if cand_cnt[q] >= 2),
    }
    return LibraryPlan(
        mem_keys=selected,
        mem_texts=[text_of[k] for k in selected],
        mem_positions=[theta_of[k] for k in selected],
        key_to_idx=key_to_idx,
        coverage=coverage,
    )


# ==============================================================================
# 3. 语义簇（余弦 k-means + bigram 关键词命名）
# ==============================================================================
def _kmeans_cosine(x: np.ndarray, k: int, iters: int = 60, seed: int = 0,
                   restarts: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """余弦 k-means（k-means++ 初始化 + 多次重启取簇内相似度最高的解）。"""
    best: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
    for r in range(max(1, restarts)):
        labels, centers = _kmeans_once(x, k, iters, seed * 1000 + r)
        score = float((x * centers[labels]).sum())
        if best is None or score > best[0]:
            best = (score, labels, centers)
    return best[1], best[2]


def _kmeans_once(x: np.ndarray, k: int, iters: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(x)
    k = min(k, n)
    centers = [x[rng.integers(n)]]
    for _ in range(k - 1):
        sim = x @ np.stack(centers).T
        d = np.clip(1.0 - sim.max(axis=1), 1e-6, None)
        centers.append(x[rng.choice(n, p=d / d.sum())])
    c = np.stack(centers).astype(np.float32)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        labels = (x @ c.T).argmax(axis=1)
        for j in range(k):
            m = labels == j
            if m.any():
                v = x[m].mean(axis=0)
                c[j] = v / (np.linalg.norm(v) + 1e-9)
    return labels, c


def _text_bigrams(text: str) -> List[str]:
    out: List[str] = []
    for seg in re.sub(r"[^\u4e00-\u9fff]+", " ", text).split():
        for i in range(len(seg) - 1):
            bg = seg[i:i + 2]
            if bg in _STOP_BIGRAMS or any(ch in _BAD_CHARS for ch in bg):
                continue
            out.append(bg)
    return out


def _name_clusters(texts: Sequence[str], labels: Sequence[int]) -> Tuple[Dict[int, str], Dict[int, str]]:
    """
    簇名用「簇内过表达」的 bigram（TF-IDF 思路），而不是简单词频。

    简单词频会选出「进行 / 介绍 / 主要」这类全库通用的虚词组合，六个簇看起来一模一样。
    这里算 lift = 簇内占比 / 全库占比，只保留簇内至少出现 2 次且明显过表达的词。
    """
    glob: collections.Counter = collections.Counter()
    per: Dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for t, lab in zip(texts, labels):
        for bg in _text_bigrams(t):
            glob[bg] += 1
            per[int(lab)][bg] += 1
    total = max(sum(glob.values()), 1)

    names: Dict[int, str] = {}
    shorts: Dict[int, str] = {}
    for lab in sorted(per):
        n = max(sum(per[lab].values()), 1)
        scored = []
        for bg, c in per[lab].items():
            if c < 2:
                continue
            lift = (c / n) / ((glob[bg] + 0.5) / total)
            scored.append((c * math.log1p(lift), bg))
        scored.sort(reverse=True)
        top = [bg for _, bg in scored[:2]]
        name = "·".join(top) if top else f"语义簇{lab}"
        names[lab] = name
        shorts[lab] = top[0][:4] if top else name[:4]
    return names, shorts


def cluster_memories(vecs: torch.Tensor, texts: Sequence[str], k: int = 6,
                     seed: int = 0) -> Tuple[List[int], Dict[int, str], Dict[int, str]]:
    x = torch.nn.functional.normalize(vecs.float(), dim=-1).numpy()
    labels, _ = _kmeans_cosine(x, k=k, seed=seed)
    # 簇编号按簇大小降序重排，让面板上的颜色顺序稳定
    order = collections.Counter(labels.tolist()).most_common()
    remap = {old: new for new, (old, _) in enumerate(order)}
    labels = np.vectorize(remap.get)(labels)
    names, shorts = _name_clusters(list(texts), labels.tolist())
    return labels.tolist(), names, shorts


# ==============================================================================
# 4. 组装环境（记忆库 + 训练/验证张量）
# ==============================================================================
@dataclass
class RealEnvironment:
    bank: DynamicMemoryBank
    train_queries: torch.Tensor
    train_teacher: torch.Tensor
    train_cand_idx: List[List[int]]
    train_cand_mask: torch.Tensor          # [Nt, M] bool
    train_gold_mask: torch.Tensor          # [Nt, M] bool
    val_queries: torch.Tensor
    val_teacher: torch.Tensor
    val_cand_idx: List[List[int]]
    val_cand_mask: torch.Tensor
    val_gold_mask: torch.Tensor
    test_query_text: str
    test_query_vec: torch.Tensor
    train_q_texts: List[str]
    val_q_texts: List[str]
    topic_names: Dict[int, str]
    topic_shorts: Dict[int, str]
    stats: Dict[str, Any]


def _masks(cand_idx: List[List[int]], teacher: torch.Tensor, n_mem: int):
    """候选池 mask + gold(teacher 在池内并列最高) mask，供向量化评估使用。"""
    n = len(cand_idx)
    cand = torch.zeros(n, n_mem, dtype=torch.bool, device=teacher.device)
    gold = torch.zeros(n, n_mem, dtype=torch.bool, device=teacher.device)
    for i, idxs in enumerate(cand_idx):
        if not idxs:
            continue
        cand[i, torch.tensor(idxs, dtype=torch.long, device=teacher.device)] = True
        t = teacher[i][torch.tensor(idxs, dtype=torch.long, device=teacher.device)]
        gold[i, torch.tensor(idxs, dtype=torch.long, device=teacher.device)] = t >= (t.max() - 1e-9)
    return cand, gold


def _normalize_teacher(
    ds: RouterDataset,
    qid: int,
    key_to_idx: Dict[str, int],
    hard_threshold: Optional[float],
) -> Tuple[List[int], List[float]]:
    """
    把一条 query 的 K 个候选映射进库索引，并在库内重新归一化。

    hard_threshold 不为 None 时走「硬标签」模式：llm >= 阈值记为 1，其余为 0。
    原版 soft 标签的熵是 1.995 / ln(10)=2.303，几乎均匀，这是路由学不出锐利排序的根因；
    硬标签用于对照实验，量化“标签锐利度”对 A/B 结论的影响。
    """
    idxs: List[int] = []
    weights: List[float] = []
    for ki, c in enumerate(ds.cands[qid]):
        gi = key_to_idx.get(_mem_key(c["text"]))
        if gi is None:
            continue
        if hard_threshold is not None:
            w = 1.0 if float(c.get("llm") or 0.0) >= hard_threshold else 0.0
        else:
            # soft 模式必须按候选在原始 K 序列里的位置取概率，不能按库内序号取
            w = float(ds.teacher[qid][ki].item())
        idxs.append(gi)
        weights.append(w)

    total = sum(weights)
    if total <= 1e-9:
        return [], []
    return idxs, [w / total for w in weights]


def build_real_environment(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    library_size: int = 240,
    num_train: int = 200,
    num_val: int = 165,
    n_clusters: int = 6,
    hard_threshold: Optional[float] = None,
    seed: int = 42,
) -> RealEnvironment:
    """读取真实语料 -> 去重选库 -> 语义聚类 -> 切分训练/验证 -> 组装 DynamicMemoryBank。"""
    ds = load_router_dataset(data_dir)
    plan = build_library(ds, size=library_size)

    # ---------- 记忆库向量与主题 ----------
    mem_vecs = torch.stack([ds.mem_vecs[qi, ki] for qi, ki in plan.mem_positions]).float()
    labels, topic_names, topic_shorts = cluster_memories(mem_vecs, plan.mem_texts, k=n_clusters, seed=seed)

    for tid, name in topic_names.items():
        TOPIC_NAMES[tid] = name
        TOPIC_T_SEM_STATE.setdefault(tid, 0.5)

    bank = DynamicMemoryBank(embed_dim=ds.dim)
    for i, text in enumerate(plan.mem_texts):
        bank.add_memory(mem_vecs[i].to(device), text=text, topic_id=int(labels[i]))

    # ---------- 按 query 组装 teacher ----------
    usable: List[Tuple[int, List[int], List[float]]] = []
    skipped = 0
    for qid in range(ds.n_queries):
        idxs, weights = _normalize_teacher(ds, qid, plan.key_to_idx, hard_threshold)
        if len(idxs) < 2 or sum(1 for w in weights if w > 0) < 1:
            skipped += 1
            continue
        usable.append((qid, idxs, weights))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(usable)).tolist()
    usable = [usable[i] for i in order]

    num_train = min(num_train, max(1, len(usable) - 20))
    num_val = min(num_val, len(usable) - num_train)
    pick_train = usable[:num_train]
    pick_val = usable[num_train:num_train + num_val]

    def _pack(picks):
        qv, tv, cand, texts, qids = [], [], [], [], []
        for qid, idxs, weights in picks:
            row = torch.zeros(len(bank), dtype=torch.float32)
            for gi, w in zip(idxs, weights):
                row[gi] = w
            qv.append(ds.query_vecs[qid])
            tv.append(row)
            cand.append(idxs)
            texts.append(ds.queries[qid])
            qids.append(qid)
        return (torch.stack(qv).to(device), torch.stack(tv).to(device), cand, texts, qids)

    train_queries, train_teacher, train_cand, train_texts, train_qids = _pack(pick_train)
    val_queries, val_teacher, val_cand, val_texts, _ = _pack(pick_val)

    # 测试 query 取一条验证集 query（真实、非手写）
    test_text = val_texts[0] if val_texts else train_texts[0]
    test_vec = val_queries[0] if len(val_texts) else train_queries[0]

    # 原始 10 候选上的 teacher 熵，用来区分「标签本身很软」和「落库后候选变少造成的假锐利」
    raw = ds.teacher[torch.tensor(train_qids)] if train_qids else ds.teacher[:1]
    raw_entropy = float(-(raw.clamp_min(1e-9).log() * raw).sum(-1).mean())

    stats = {
        **plan.coverage,
        "embed_dim": ds.dim,
        "n_train": len(train_texts),
        "n_val": len(val_texts),
        "skipped_queries": skipped,
        "label_mode": "hard" if hard_threshold is not None else "soft",
        "teacher_entropy_raw": round(raw_entropy, 4),
        "teacher_entropy_mean": round(
            float(-(train_teacher.clamp_min(1e-9).log() * train_teacher).sum(-1).mean()), 4
        ),
        "nonzero_per_row": round(float((train_teacher > 0).float().sum(-1).mean()), 2),
    }

    tr_cand_mask, tr_gold_mask = _masks(train_cand, train_teacher, len(bank))
    va_cand_mask, va_gold_mask = _masks(val_cand, val_teacher, len(bank))

    return RealEnvironment(
        bank=bank,
        train_queries=train_queries,
        train_teacher=train_teacher,
        train_cand_idx=train_cand,
        train_cand_mask=tr_cand_mask,
        train_gold_mask=tr_gold_mask,
        val_queries=val_queries,
        val_teacher=val_teacher,
        val_cand_idx=val_cand,
        val_cand_mask=va_cand_mask,
        val_gold_mask=va_gold_mask,
        test_query_text=test_text,
        test_query_vec=test_vec,
        train_q_texts=train_texts,
        val_q_texts=val_texts,
        topic_names=topic_names,
        topic_shorts=topic_shorts,
        stats=stats,
    )


# ==============================================================================
# 5. 评估工具（训练脚本与面板共用）
# ==============================================================================
@torch.no_grad()
def _pooled_metrics(logits: torch.Tensor, teacher: torch.Tensor,
                    cand_mask: torch.Tensor, gold_mask: torch.Tensor) -> Dict[str, float]:
    """
    向量化的池内排名：把非候选位置 mask 掉，只在该 query 自己的候选池里比大小。
    gold 取「teacher 在池内并列最高」的全部位置——3 条爬虫记忆权重都为 1.0 时，
    命中任意一条都算对，不能只认 argmax（那对并列标签不公平）。
    """
    neg = torch.full_like(logits, float("-inf"))
    pool = torch.where(cand_mask, logits, neg)
    gold_logit = torch.where(gold_mask, logits, neg).max(dim=-1).values
    # 严格大于 gold 最优分的池内候选数 = gold 的最优排名（0-based）
    rank = ((pool > gold_logit.unsqueeze(-1)) & cand_mask & ~gold_mask).sum(dim=-1)
    kl = torch.nn.functional.kl_div(
        torch.log_softmax(logits, dim=-1), teacher, reduction="batchmean"
    ).item()
    n = max(cand_mask.any(dim=-1).sum().item(), 1)
    return {
        "kl": kl,
        "hit1": (rank == 0).sum().item() / n,
        "hit3": (rank < 3).sum().item() / n,
        "mrr": float((1.0 / (rank.float() + 1.0))[cand_mask.any(dim=-1)].mean().item()),
    }


@torch.no_grad()
def evaluate_router(
    model: torch.nn.Module,
    memory_matrix: torch.Tensor,
    queries: torch.Tensor,
    teacher: torch.Tensor,
    cand_mask: torch.Tensor,
    gold_mask: torch.Tensor,
    batch: int = 128,
) -> Dict[str, float]:
    """返回 kl / hit1 / hit3 / mrr（池内排名，模拟真实检索精排场景）。"""
    was_training = model.training
    model.eval()
    logits = torch.cat([model(queries[i:i + batch], memory_matrix)
                        for i in range(0, len(queries), batch)], dim=0)
    out = _pooled_metrics(logits, teacher, cand_mask, gold_mask)
    if was_training:
        model.train()
    return out


@torch.no_grad()
def evaluate_bge_baseline(
    bank: DynamicMemoryBank,
    queries: torch.Tensor,
    teacher: torch.Tensor,
    cand_mask: torch.Tensor,
    gold_mask: torch.Tensor,
    scale: float = 8.0,
) -> Dict[str, float]:
    """不训练，直接用原始 BGE 余弦在候选池内排序——这是 Router 必须打败的下限。"""
    mem = torch.nn.functional.normalize(bank.get_matrix(), dim=-1)
    q = torch.nn.functional.normalize(queries, dim=-1)
    return _pooled_metrics((q @ mem.T) * scale, teacher, cand_mask, gold_mask)

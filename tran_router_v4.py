"""
Tran-Transformer V6.0: 类脑记忆路由（赫布唤醒 + 遗忘衰减 + 微专家 MoE 双塔）
==============================================================================
从 V4.0（512 维真实向量 + 双层温度 + 双层惩罚）升级为 V6.0「类脑版」：

1. 记忆寿命（DynamicMemoryBank）
   - decay_utilities()   ：遗忘衰减，效用向 0 收敛（线性 / 指数两种模式，零附近不过冲）
   - update_utility()    ：赫布唤醒，沉睡记忆（utility < -0.5）一旦被正反馈命中，效用暴涨
   - utility_history     ：逐轮效用轨迹，供 Web 面板画“记忆寿命曲线”

2. 路由网络（DualTowerTranRouter）
   - 每塔由 2 个「微专家 MoE 块」堆叠：gate 软路由 2 个 GELU 专家 + 残差 + LayerNorm
   - 专家分工可观测：expert_usage() 返回每层每专家的平均门控权重
   - 保留 V4.0 结构（LegacyDualTowerRouter）用于同口径 A/B 对照

3. 双层温度与双层惩罚完整保留，惩罚路径会打印赫布唤醒事件

设备：自动适配 CUDA / CPU；Embedding：BAAI/bge-small-zh-v1.5（512 维，hf-mirror 镜像）
"""

import math
import os

# 必须在导入 sentence_transformers / huggingface_hub 之前设置国内镜像环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 避免本机开代理时国内镜像走代理被断开连接
os.environ.setdefault("NO_PROXY", "hf-mirror.com,*.hf-mirror.com")

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer


# 自动适配 GPU / CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 全局主题第一层温度状态表：记录每个主题当前的语义发散度 T_sem
TOPIC_T_SEM_STATE: Dict[int, float] = {
    0: 0.5,  # 主题 0：Playwright 爬虫排错
    1: 0.5,  # 主题 1：Python 代码规范
    2: 0.5,  # 主题 2：系统架构设计
    3: 0.5,  # 主题 3：哲学鸡汤
}

TOPIC_NAMES: Dict[int, str] = {
    0: "Playwright爬虫排错",
    1: "Python代码规范",
    2: "系统架构设计",
    3: "哲学鸡汤",
}

# ---------------------------------------------------------------- 类脑超参
UTILITY_MIN = -2.0      # 效用下界（深睡）
UTILITY_MAX = 3.0       # 效用上界（肌肉记忆）
WAKE_THRESHOLD = -0.5   # 低于此值视为“沉睡的边缘记忆”，才具备被唤醒资格
WAKE_GAIN = 3.0         # 赫布唤醒：本次正反馈的放大倍数
WAKE_PULL = 0.2         # 赫布唤醒：旧负效用的残留系数（不会被整段继承，也不会被清零）
DECAY_EPS = 1e-3        # 效用绝对值低于它直接归零，避免无限尾巴


def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证实验结果可复现。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_vram_usage(stage: str) -> None:
    """打印当前 GPU 显存占用（若无可用 CUDA 环境则给出 CPU 提示）。"""
    if torch.cuda.is_available():
        print(f"[{stage}] 当前显存占用: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    else:
        print(f"[{stage}] 当前显存占用: 0.00 MB (未检测到 CUDA，当前在 CPU 上运行)")


def encode_texts(model: SentenceTransformer, texts: Sequence[str]) -> torch.Tensor:
    """
    使用真实 Embedding 模型编码中文文本，并返回位于目标设备上的普通可计算张量。
    注：显式 .detach().clone() 以脱离 inference_mode 张量限制，确保后续双塔前向与反向传播正常。
    """
    emb = model.encode(
        list(texts),
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    return emb.detach().clone().to(device=device, dtype=torch.float32)


# ==============================================================================
# 阶段 1：真实中文记忆库与强模型蒸馏数据集构建
# ==============================================================================
@dataclass
class MemoryItem:
    """单条真实文本记忆元信息（含类脑寿命字段）。"""
    topic_id: int
    text: str
    vector: torch.Tensor
    utility: float = 0.0        # 第二层运行时效用偏置 (MemRL 思路)
    hits: int = 0               # 被抽样命中的累计次数
    wake_count: int = 0         # 被赫布唤醒的累计次数
    sleep_rounds: int = 0       # 连续经历遗忘回合数（被命中后归零）
    peak_utility: float = 0.0   # 历史最高效用（用于“刻进 DNA”的可视化）


class DynamicMemoryBank:
    """支持运行时动态增删、遗忘衰减与赫布唤醒的记忆库（张量常驻目标 device）。"""

    def __init__(self, embed_dim: int = 512) -> None:
        self.embed_dim = embed_dim
        self.items: List[MemoryItem] = []
        self.wake_events: List[Dict[str, Any]] = []      # 唤醒事件流（供面板展示）
        self.utility_history: List[List[float]] = []     # 每个遗忘回合后的全库效用快照
        self.decay_rounds_done: int = 0

    # ---------------------------------------------------------------- 基础操作
    def add_memory(self, vector: torch.Tensor, text: str, topic_id: int = 0, utility: float = 0.0) -> int:
        if vector.shape != (self.embed_dim,):
            raise ValueError(f"向量维度应为 ({self.embed_dim},)，实际收到 {tuple(vector.shape)}")
        self.items.append(
            MemoryItem(
                topic_id=topic_id,
                text=text,
                vector=vector.detach().clone().to(device),
                utility=utility,
                peak_utility=utility,
            )
        )
        return len(self.items) - 1

    def get_matrix(self) -> torch.Tensor:
        return torch.stack([item.vector for item in self.items], dim=0)

    def get_utilities(self) -> torch.Tensor:
        return torch.tensor([item.utility for item in self.items], dtype=torch.float32, device=device)

    def __len__(self) -> int:
        return len(self.items)

    # ---------------------------------------------------------------- 类脑核心
    def update_utility(self, indices: Sequence[int], delta: float) -> List[Dict[str, Any]]:
        """
        更新效用值，并触发赫布唤醒机制。

        与“朴素版”的三处差别（很关键，否则唤醒分支永远不触发 / 会把奖赏做成惩罚）：
          1. 触发条件看的是「更新前」的效用：old < WAKE_THRESHOLD 且 delta > 0；
          2. 唤醒值 = old * WAKE_PULL + delta * WAKE_GAIN，
             直接把「负值 × 3」会越乘越负（把顿悟写成了二次惩罚）；
          3. 命中即 sleep_rounds 归零，并记入 wake_events 供面板回放。
        """
        events: List[Dict[str, Any]] = []
        for idx in indices:
            item = self.items[int(idx)]
            old_utility = item.utility
            new_utility = old_utility + float(delta)
            item.hits += 1

            # 💡 赫布唤醒（Hebbian Wake-up）：沉睡的边缘记忆被正反馈意外唤醒
            if old_utility < WAKE_THRESHOLD and delta > 0:
                new_utility = old_utility * WAKE_PULL + float(delta) * WAKE_GAIN
                item.wake_count += 1
                event = {
                    "idx": int(idx),
                    "old": round(old_utility, 3),
                    "new": round(max(UTILITY_MIN, min(UTILITY_MAX, new_utility)), 3),
                    "delta": round(float(delta), 3),
                    "wake_count": item.wake_count,
                    "round": self.decay_rounds_done,
                }
                events.append(event)
                self.wake_events.append(event)
                print(
                    f"⚡ [赫布唤醒触发] 记忆 {idx} 被重新激活！"
                    f"Utility: {event['old']:+.2f} -> {event['new']:+.2f}"
                    f" (沉睡 {item.sleep_rounds} 回合, 第 {item.wake_count} 次唤醒)"
                )

            # 限制上下界，防止无限膨胀
            item.utility = max(UTILITY_MIN, min(UTILITY_MAX, new_utility))
            item.peak_utility = max(item.peak_utility, item.utility)
            item.sleep_rounds = 0 if delta > 0 else item.sleep_rounds

        self.utility_history.append([round(i.utility, 4) for i in self.items])
        return events

    def decay_utilities(self, decay_rate: float = 0.05, mode: str = "linear") -> List[float]:
        """
        💡 遗忘衰减（Time Decay）：未被激活的记忆慢慢遗忘。

        mode="linear"：每轮向 0 逼近固定步长（步长被 |utility| 截断，不会越过 0 反向变号）
        mode="exp"   ：每轮按比例衰减，越接近 0 衰减越慢（更接近生物遗忘曲线）

        返回本轮结束后的全库效用快照。
        """
        if not 0.0 <= decay_rate < 1.0:
            raise ValueError("decay_rate 必须落在 [0, 1) 区间")

        for item in self.items:
            u = item.utility
            if abs(u) <= DECAY_EPS:
                item.utility = 0.0
                item.sleep_rounds += 1
                continue
            if mode == "exp":
                item.utility = u * (1.0 - decay_rate)
            else:
                step = min(decay_rate, abs(u))        # 关键：不让衰减把符号打翻
                item.utility = u - math.copysign(step, u)
            item.sleep_rounds += 1

        self.decay_rounds_done += 1
        snapshot = [round(i.utility, 4) for i in self.items]
        self.utility_history.append(snapshot)
        return snapshot

    # ---------------------------------------------------------------- 观测
    def sleeping_count(self) -> int:
        return sum(1 for i in self.items if i.utility < WAKE_THRESHOLD)

    def utility_stats(self) -> Dict[str, float]:
        if not self.items:
            return {"mean": 0.0, "min": 0.0, "max": 0.0}
        us = [i.utility for i in self.items]
        return {
            "mean": round(sum(us) / len(us), 4),
            "min": round(min(us), 4),
            "max": round(max(us), 4),
        }


def build_toy_environment(
    embed_model: SentenceTransformer,
) -> Tuple[DynamicMemoryBank, torch.Tensor, torch.Tensor, str, torch.Tensor]:
    """
    构建 10 条记忆的「玩具」场景（V6.0 演示用），模拟蒸馏训练集以及测试 Query。

    真实 240 条私有语料不走这里，见 real_dataset.build_real_environment。
    记忆分布：
      - ID 0~2：3 条 Playwright 爬虫报错解决方案
      - ID 3~5：3 条 Python 代码规范
      - ID 6~7：2 条系统架构设计
      - ID 8~9：2 条哲学鸡汤
    """
    raw_memories: List[Tuple[int, str]] = [
        # 0: Playwright 爬虫排错 (3条)
        (0, "Playwright 报 SSL 证书验证错误时，在 browser.new_context(ignore_https_errors=True) 中开启忽略 HTTPS 错误。"),
        (0, "Playwright 启动 Chromium 遭遇自签名证书拦截，可配置 launch(args=['--ignore-certificate-errors']) 启动参数。"),
        (0, "Playwright 抓取目标站点出现 TLS 握手超时，需排查系统代理 HTTP_PROXY 配置或关闭无头模式调试。"),
        # 1: Python 代码规范 (3条)
        (1, "Python 函数应编写完整的 Type Hints 类型注解与清晰 Docstring，避免隐式修改全局可变对象。"),
        (1, "PyTorch 训练中建议使用 optimizer.zero_grad(set_to_none=True) 释放梯度显存，并避免原地修改计算图张量。"),
        (1, "业务接口入参校验优先采用 dataclass 或 Pydantic 模型，避免使用裸字典带来的字段拼写隐患。"),
        # 2: 系统架构设计 (2条)
        (2, "大规模记忆检索应采用两阶段漏斗：粗排向量索引缩减候选集，再由轻量概率路由精排。"),
        (2, "双塔结构将 Query 与 Memory 独立映射后做点积打分，支持记忆库热插拔而无需修改输出层维度。"),
        # 3: 哲学鸡汤 (2条)
        (3, "真正的灵感往往来自跨界碰撞：当线性思考陷入死胡同时，不妨允许自己短暂偏离既定轨道。"),
        (3, "慢就是快，持续接收微小的真实反馈并自我修正，远胜过闭门造车式的完美空想。"),
    ]

    bank = DynamicMemoryBank(embed_dim=512)
    memory_vecs = encode_texts(embed_model, [text for _, text in raw_memories])
    for (topic_id, text), vec in zip(raw_memories, memory_vecs):
        bank.add_memory(vec, text=text, topic_id=topic_id)

    # 模拟强模型蒸馏数据集：(真实中文 Query, 强模型软偏好权重)
    # 重点体现：遇到爬虫报错时，强模型给 3 条爬虫记忆高权重(1.0)，给前 2 条代码规范中等权重(0.35)
    distill_specs: List[Tuple[str, Dict[int, float]]] = [
        # Playwright 爬虫类 Query -> 3 条爬虫高权重 + 2 条 Python 规范中等权重
        ("Playwright 打开网页提示 SSL certificate verify failed 怎么办？", {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.35, 4: 0.35}),
        ("自动化爬虫访问 HTTPS 接口证书报错怎么绕过校验？", {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.35, 4: 0.35}),
        ("Chromium 无头浏览器抓取内网自签名网站被 TLS 拦截怎么修？", {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.35, 4: 0.35}),
        ("Playwright 脚本请求目标网站总是卡在 SSL 握手失败", {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.35, 4: 0.35}),
        # Python 规范类 Query -> 代码规范高权重 + 少量架构中等权重
        ("Python 项目里如何写出更规范、易维护的函数和类型约束？", {3: 1.0, 4: 1.0, 5: 1.0, 6: 0.25}),
        ("PyTorch 写训练循环有什么性能优化和显存安全规范？", {3: 1.0, 4: 1.0, 5: 1.0, 7: 0.25}),
        ("接口传参总是用 dict 很容易写错字段名怎么重构？", {3: 1.0, 4: 1.0, 5: 1.0}),
        # 系统架构类 Query -> 架构设计高权重 + 少量代码规范中等权重
        ("百万级记忆库如果直接全量计算路由概率太慢怎么优化架构？", {6: 1.0, 7: 1.0, 4: 0.25}),
        ("怎样让记忆路由器在不重新训练的前提下动态新增记忆？", {6: 1.0, 7: 1.0, 3: 0.25}),
        # 哲学鸡汤类 Query -> 哲学鸡汤高权重
        ("做技术研究卡壳了毫无思路，有没有什么打破思维定势的建议？", {8: 1.0, 9: 1.0}),
        ("项目迭代总是想一步到位结果迟迟落不了地怎么办？", {8: 1.0, 9: 1.0, 6: 0.2}),
    ]

    train_queries = encode_texts(embed_model, [q for q, _ in distill_specs])
    teacher_probs_list: List[torch.Tensor] = []
    for _, weight_map in distill_specs:
        w = torch.full((len(bank),), 0.01, dtype=torch.float32, device=device)
        for mem_idx, val in weight_map.items():
            w[mem_idx] = val
        teacher_probs_list.append(w / w.sum())
    teacher_probs = torch.stack(teacher_probs_list, dim=0)

    # 真实测试 Query
    test_query_text = "我的 Playwright 又报 SSL 错误了，怎么设置才能忽略证书？"
    test_query_vec = encode_texts(embed_model, [test_query_text]).squeeze(0)

    return bank, train_queries, teacher_probs, test_query_text, test_query_vec


# ==============================================================================
# 阶段 2：微专家 MoE 双塔路由网络（V6.0）
# ==============================================================================
class MicroMoEBlock(nn.Module):
    """
    微小 MoE 块：2 个 GELU 专家 + 软门控 + 残差 + LayerNorm。

    为什么不是简单把 Linear 换深：单纯堆两层 MLP 只是加深映射，仍然是“一条通路”。
    这里让每个 token 由门控动态加权两个专家（专家 A 偏线性/字面、专家 B 偏非线性组合），
    门控权重本身可观测——这就是面板上“专家分工”的数据来源。
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_experts: int = 2) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.gate = nn.Linear(in_dim, n_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, out_dim),
                )
                for _ in range(n_experts)
            ]
        )
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = F.softmax(self.gate(x), dim=-1)                      # [N, E]
        expert_out = torch.stack([exp(x) for exp in self.experts], dim=1)   # [N, E, out]
        mixed = (expert_out * gate.unsqueeze(-1)).sum(dim=1)
        return self.norm(mixed + self.skip(x)), gate


class MoETower(nn.Module):
    """单塔：2 个微专家 MoE 块堆叠，末端 LayerNorm（不做池化，逐 token 输出）。"""

    def __init__(self, input_dim: int, proj_dim: int, n_experts: int = 2) -> None:
        super().__init__()
        mid_dim = max(input_dim // 2, proj_dim * 2)
        self.block1 = MicroMoEBlock(input_dim, mid_dim, mid_dim, n_experts)
        self.block2 = MicroMoEBlock(mid_dim, max(mid_dim // 2, proj_dim), proj_dim, n_experts)
        self.norm = nn.LayerNorm(proj_dim)
        self._gate_snapshot: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, gate1 = self.block1(x)
        h, gate2 = self.block2(h)
        # 记录门控均值：形状 [层数, 专家数]，供面板展示“专家分工”
        self._gate_snapshot = torch.stack([gate1.mean(0), gate2.mean(0)]).detach()
        return self.norm(h)


class DualTowerTranRouter(nn.Module):
    """V6.0 双塔概率记忆路由器：微专家 MoE + 双塔各自独立映射 + 点积打分。"""

    def __init__(
        self,
        input_dim: int = 512,
        proj_dim: int = 128,
        logit_scale: float = 8.0,
        n_experts: int = 2,
    ) -> None:
        super().__init__()
        self.query_tower = MoETower(input_dim, proj_dim, n_experts)
        self.memory_tower = MoETower(input_dim, proj_dim, n_experts)
        self.logit_scale = logit_scale

    def forward(
        self,
        queries: torch.Tensor,
        memory_matrix: torch.Tensor,
        utilities: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        single_query = queries.dim() == 1
        if single_query:
            queries = queries.unsqueeze(0)

        q_emb = F.normalize(self.query_tower(queries), p=2, dim=-1)
        m_emb = F.normalize(self.memory_tower(memory_matrix), p=2, dim=-1)
        logits = (q_emb @ m_emb.T) * self.logit_scale

        if utilities is not None:
            logits = logits + utilities.unsqueeze(0)

        return logits.squeeze(0) if single_query else logits

    @torch.no_grad()
    def expert_usage(self) -> List[List[float]]:
        """返回 [层][专家] 的平均门控权重（query 塔与 memory 塔取平均）。"""
        snaps = [t._gate_snapshot for t in (self.query_tower, self.memory_tower) if t._gate_snapshot is not None]
        if not snaps:
            return []
        merged = torch.stack(snaps).mean(dim=0)          # [层, 专家]
        return [[round(float(v), 4) for v in row] for row in merged]


class LegacyDualTowerRouter(nn.Module):
    """V4.0 原版双塔（单层 256 隐层），仅用于同口径 A/B 对照，不参与正式流程。"""

    def __init__(self, input_dim: int = 512, proj_dim: int = 128, logit_scale: float = 8.0) -> None:
        super().__init__()
        self.query_tower = nn.Sequential(nn.Linear(input_dim, 256), nn.GELU(), nn.Linear(256, proj_dim))
        self.memory_tower = nn.Sequential(nn.Linear(input_dim, 256), nn.GELU(), nn.Linear(256, proj_dim))
        self.logit_scale = logit_scale

    def forward(self, queries, memory_matrix, utilities=None):
        single_query = queries.dim() == 1
        if single_query:
            queries = queries.unsqueeze(0)
        q_emb = F.normalize(self.query_tower(queries), p=2, dim=-1)
        m_emb = F.normalize(self.memory_tower(memory_matrix), p=2, dim=-1)
        logits = (q_emb @ m_emb.T) * self.logit_scale
        if utilities is not None:
            logits = logits + utilities.unsqueeze(0)
        return logits.squeeze(0) if single_query else logits


def train_distillation(
    router: nn.Module,
    bank: DynamicMemoryBank,
    train_queries: torch.Tensor,
    teacher_probs: torch.Tensor,
    epochs: int = 150,
    lr: float = 3e-3,
    verbose: bool = True,
) -> Dict[str, Any]:
    """使用 KL 散度将强模型偏好分布蒸馏给双塔路由器，返回训练历史。"""
    optimizer = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
    memory_matrix = bank.get_matrix()
    history: Dict[str, Any] = {"loss": [], "hit3": []}
    # teacher 里同一 Query 的 3 条爬虫记忆权重都是 1.0（并列第一），
    # 所以用「是否落进 teacher top-3」衡量，而不是严格 argmax 相等（后者对并列标签不公平）
    teacher_top3 = teacher_probs.topk(3, dim=-1).indices

    router.train()
    if verbose:
        print("\n--- [阶段 2] 双塔路由器 KL 散度知识蒸馏训练 ---")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = router(train_queries, memory_matrix)
        log_probs = F.log_softmax(logits, dim=-1)
        loss = kl_loss_fn(log_probs, teacher_probs)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            hit3 = sum(
                1 for i in range(len(train_queries))
                if int(logits[i].argmax()) in teacher_top3[i].tolist()
            ) / len(train_queries)
        history["loss"].append(loss.item())
        history["hit3"].append(hit3)

        if verbose and (epoch == 1 or epoch % 50 == 0 or epoch == epochs):
            print(
                f"Epoch {epoch:3d}/{epochs} | KL Distillation Loss: {loss.item():.5f} | "
                f"gold@1（命中 teacher top3）: {hit3:.3f}"
            )
    return history


# ==============================================================================
# 阶段 3 & 4：双层温度语义发散 + 概率采样 + 双层惩罚
# ==============================================================================
def simulate_semantic_rewrite(
    query_vec: torch.Tensor,
    T_sem: float,
    num_rewrites: int = 3,
    low_temp_threshold: float = 0.2,
    noise_strength: float = 0.25,
) -> torch.Tensor:
    """
    第一层温度 (T_sem)：对真实 512 维文本向量进行语义重写与发散。
    - 低温 (<= 0.2)：直接返回原始 query_vec（形状 (1, 512)），精准对齐原意。
    - 高温 (> 0.2)：在真实文本向量基础上叠加随机扰动并重新 F.normalize，生成 3 个衍生视角向量。
    """
    base = F.normalize(query_vec.detach(), p=2, dim=-1)
    if T_sem <= low_temp_threshold:
        return base.unsqueeze(0)

    derivatives: List[torch.Tensor] = []
    for _ in range(num_rewrites):
        perturbation = T_sem * noise_strength * torch.randn_like(base)
        rewritten = F.normalize(base + perturbation, p=2, dim=-1)
        derivatives.append(rewritten)
    return torch.stack(derivatives, dim=0)


def compute_dual_layer_logits(
    router: nn.Module,
    rewritten_queries: torch.Tensor,
    bank: DynamicMemoryBank,
    agg: str = "mean",
) -> torch.Tensor:
    per_view_logits = router(
        rewritten_queries,
        bank.get_matrix(),
        utilities=bank.get_utilities(),
    )
    if agg == "max":
        return per_view_logits.max(dim=0).values
    return per_view_logits.mean(dim=0)


@torch.no_grad()
def dual_temp_infer(
    router: nn.Module,
    query_vec: torch.Tensor,
    bank: DynamicMemoryBank,
    T_sem: float,
    T_ret: float,
    num_samples: int = 3,
) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
    router.eval()
    rewritten_queries = simulate_semantic_rewrite(query_vec, T_sem=T_sem)
    final_logits = compute_dual_layer_logits(router, rewritten_queries, bank, agg="mean")
    probs = F.softmax(final_logits / T_ret, dim=-1)
    sampled_indices = torch.multinomial(probs, num_samples=num_samples, replacement=False)
    return sampled_indices.tolist(), probs, rewritten_queries


def dual_penalize(
    router: nn.Module,
    optimizer: torch.optim.Optimizer,
    topic_id: int,
    rewritten_queries: torch.Tensor,
    bank: DynamicMemoryBank,
    selected_memory_indices: Sequence[int],
    reward: float = -1.0,
    T_ret: float = 0.9,
    t_sem_step: float = 0.35,
    min_t_sem: float = 0.1,
    max_t_sem: float = 1.0,
    utility_lr: float = 0.8,
) -> Dict[str, Any]:
    """双层惩罚：第一层调低 TOPIC_T_SEM_STATE，第二层扣减记忆 utility 并做 REINFORCE 梯度更新。"""
    old_t_sem = TOPIC_T_SEM_STATE[topic_id]
    new_t_sem = max(min_t_sem, min(max_t_sem, old_t_sem + t_sem_step * reward))
    TOPIC_T_SEM_STATE[topic_id] = round(new_t_sem, 4)

    old_utilities = [bank.items[idx].utility for idx in selected_memory_indices]
    wake_events = bank.update_utility(selected_memory_indices, delta=utility_lr * reward)
    new_utilities = [bank.items[idx].utility for idx in selected_memory_indices]

    with torch.no_grad():
        params_before = [p.detach().clone() for p in router.parameters()]

    router.train()
    optimizer.zero_grad(set_to_none=True)
    final_logits = compute_dual_layer_logits(router, rewritten_queries, bank, agg="mean")
    log_probs = F.log_softmax(final_logits / T_ret, dim=-1)

    idx_tensor = torch.tensor(list(selected_memory_indices), dtype=torch.long, device=device)
    pg_loss = -(reward * log_probs[idx_tensor].mean())
    pg_loss.backward()
    optimizer.step()

    with torch.no_grad():
        weight_delta_l2 = sum(
            (p.detach() - p0).pow(2).sum().item() for p, p0 in zip(router.parameters(), params_before)
        ) ** 0.5

    print(
        f"[双层惩罚完成] reward={reward:+.1f} | "
        f"主题#{topic_id}({TOPIC_NAMES[topic_id]}) T_sem: {old_t_sem:.2f} -> {TOPIC_T_SEM_STATE[topic_id]:.2f}"
    )
    print(
        f"               选中记忆 {list(selected_memory_indices)} 效用值: "
        f"{[round(u, 2) for u in old_utilities]} -> {[round(u, 2) for u in new_utilities]} | "
        f"PG Loss={pg_loss.item():.4f} | 双塔权重变化 ||ΔW||₂={weight_delta_l2:.4f}"
    )
    if wake_events:
        print(f"               本轮触发 {len(wake_events)} 次赫布唤醒（详见上方 ⚡ 日志）")

    return {
        "old_t_sem": old_t_sem,
        "new_t_sem": TOPIC_T_SEM_STATE[topic_id],
        "pg_loss": pg_loss.item(),
        "weight_delta_l2": weight_delta_l2,
        "wake_events": wake_events,
    }


def print_scenario_report(
    title: str,
    sampled_ids: Sequence[int],
    probs: torch.Tensor,
    bank: DynamicMemoryBank,
    num_rewrites: int,
    T_sem: float,
    T_ret: float,
    top_n: int = 12,
) -> None:
    """
    打印概率分布（含类脑寿命字段）+ 抽样出的真实中文文本。

    记忆库上到 240 条后全量打印会刷出上千行，所以默认只展示概率最高的 top_n 条
    以及本轮抽中的条目；完整分布看 Web 面板。
    """
    print(f"\n================ {title} ================")
    print(f"参数配置: T_sem={T_sem:.2f} (衍生视角数={num_rewrites}) | T_ret={T_ret:.2f} | "
          f"记忆库 {len(bank)} 条")
    sampled_set = set(sampled_ids)
    top_idx = probs.argsort(descending=True)[:top_n].tolist()
    show = sorted(dict.fromkeys(top_idx + list(sampled_set)))
    print(f"(只显示概率最高的 {len(show)} 条 + 抽中项，完整分布见 Web 面板)")
    for idx in show:
        p = probs[idx]
        item = bank.items[idx]
        mark = " <-- [抽中]" if idx in sampled_set else ""
        state = "💤沉睡" if item.utility < WAKE_THRESHOLD else ("🔥活跃" if item.utility > 0.5 else "· 常态")
        text = item.text if len(item.text) <= 46 else item.text[:46] + "…"
        print(
            f"  ID {idx:3d} [{TOPIC_NAMES.get(item.topic_id, item.topic_id)}] | 概率: {p.item() * 100:6.2f}% | "
            f"效用: {item.utility:+.2f} {state} (休眠{item.sleep_rounds}轮/唤醒{item.wake_count}次) | "
            f"{text}{mark}"
        )

    print("\n>>> torch.multinomial 抽中的 3 条真实记忆文本:")
    for rank, idx in enumerate(sampled_ids, start=1):
        text = bank.items[idx].text
        print(f"    {rank}. 抽中 [ID {idx} | 概率 {probs[idx].item() * 100:5.2f}%]：{text[:90]}")


# ==============================================================================
# 阶段 5：类脑遗忘与赫布唤醒实验
# ==============================================================================
def run_forgetting_and_wake_demo(
    bank: DynamicMemoryBank,
    test_idx: Optional[int] = None,
    decay_rate: float = 0.1,
    decay_rounds: int = 10,
    wake_delta: float = 1.0,
    tail_rounds: int = 5,
) -> Dict[str, Any]:
    """
    亲自看一遍“记忆怎么消失、又怎么被唤醒”。

    注意：如果直接对一条 utility≈0 的记忆连做 10 轮 0.1 衰减，它会一路收敛到 0.0，
    之后 old=-0.0 不满足 old < -0.5，唤醒分支永远不会触发（这是原版补丁跑不出 ⚡ 的真正原因）。
    所以这里先把目标记忆推进深睡区（连续差评），再走「10 轮遗忘 -> 突然被正反馈命中」的完整剧本。
    """
    print("\n================ 测试 V6.0 类脑遗忘与唤醒 ================")
    if test_idx is None:
        test_idx = min(range(len(bank)), key=lambda i: bank.items[i].utility)
    target = bank.items[test_idx]

    # 对照组：同样被差评、但之后再也没有被唤醒的记忆
    control_idx = next(
        (i for i in range(len(bank)) if i != test_idx and bank.items[i].utility < -0.1),
        None,
    )

    print(f"选定边缘记忆 ID {test_idx}: 初始 utility = {target.utility:+.3f}（{target.text[:28]}...）")
    if control_idx is not None:
        print(f"对照组记忆 ID {control_idx}: 初始 utility = {bank.items[control_idx].utility:+.3f}")

    # 1) 让它深睡：模拟连续差评（真实系统里就是连续被用户打差评）
    print("\n>>> 连续 2 次差评，把它压进沉睡区 (utility < -0.5)...")
    for _ in range(2):
        bank.update_utility([test_idx], delta=-1.0)
    print(f"深睡后: 记忆 {test_idx} utility = {target.utility:+.3f}")

    # 2) 10 轮遗忘
    print(f"\n>>> 模拟 {decay_rounds} 次时间衰减 (decay_rate={decay_rate})...")
    trajectory: List[float] = [round(target.utility, 3)]
    for r in range(1, decay_rounds + 1):
        bank.decay_utilities(decay_rate=decay_rate)
        trajectory.append(round(target.utility, 3))
        if r == 1 or r % 2 == 0 or r == decay_rounds:
            extra = f" | 对照 ID{control_idx} = {bank.items[control_idx].utility:+.3f}" if control_idx is not None else ""
            print(f"    round {r:2d}: ID{test_idx} utility = {target.utility:+.3f}{extra}")
    print(f"衰减后: 记忆 {test_idx} 效用变为 {target.utility:+.3f}（逐渐被遗忘，但仍未归零）")

    # 3) 突发唤醒
    print(f"\n>>> 突发情况：该边缘记忆被高温采样偶然抽中，且大模型判定它极其有用 (delta=+{wake_delta:.1f})")
    events = bank.update_utility([test_idx], delta=wake_delta)
    print(f"唤醒后: 记忆 {test_idx} 效用变为 {target.utility:+.3f}（顿悟了！）")

    # 4) 唤醒后的“记忆惯性”：同样再衰减若干轮，看它是否还留在活跃区
    print(f"\n>>> 唤醒后同样再衰减 {tail_rounds} 轮，观察唤醒记忆与沉睡对照组的差别：")
    for r in range(1, tail_rounds + 1):
        bank.decay_utilities(decay_rate=decay_rate)
        ctrl_txt = f" | 对照 ID{control_idx} = {bank.items[control_idx].utility:+.3f}" if control_idx is not None else ""
        print(f"    round {r}: 唤醒记忆 ID{test_idx} = {target.utility:+.3f}{ctrl_txt}")

    print("\n---------------- 类脑机制小结 ----------------")
    print(f"1. 遗忘：{decay_rounds} 轮衰减把深睡记忆从 {trajectory[0]:+.2f} 拉回 {trajectory[-1]:+.2f}（向 0 收敛，不越界变号）")
    print(f"2. 唤醒：一次 delta=+{wake_delta:.1f} 的正反馈，把 {events[0]['old'] if events else 0:+.2f} 直接抬到 "
          f"{events[0]['new'] if events else 0:+.2f}（×{WAKE_GAIN:.0f} 增益 + 旧值 {WAKE_PULL:.0%} 残留）")
    print(f"3. 分化：唤醒记忆再衰减 {tail_rounds} 轮仍为 {target.utility:+.3f}，"
          f"而对照组为 {bank.items[control_idx].utility:+.3f} —— 肌肉记忆 vs 彻底遗忘")
    print(f"4. 全库状态：{bank.sleeping_count()}/{len(bank)} 条处于沉睡区，唤醒累计 "
          f"{sum(i.wake_count for i in bank.items)} 次")

    return {
        "test_idx": test_idx,
        "control_idx": control_idx,
        "trajectory": trajectory,
        "wake_event": events[0] if events else None,
        "final_utility": round(target.utility, 4),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Tran-Transformer V6.1 类脑记忆路由：真实私有语料 / 玩具场景"
    )
    ap.add_argument("--data-dir", default=None, help="router_dataset 目录（默认 chat_logs/router_dataset）")
    ap.add_argument("--toy", action="store_true", help="回到 10 条内置记忆的演示场景")
    ap.add_argument("--library", type=int, default=240, help="记忆库条数")
    ap.add_argument("--train", type=int, default=200, help="训练 query 条数")
    ap.add_argument("--val", type=int, default=165, help="验证 query 条数")
    ap.add_argument("--clusters", type=int, default=6, help="语义簇数量")
    ap.add_argument("--epochs", type=int, default=1500, help="KL 蒸馏步数")
    args = ap.parse_args()

    set_seed(42)
    print(f"运行设备: {device}")
    print_vram_usage("初始化前")

    environ = None
    if args.toy:
        model_name = "BAAI/bge-small-zh-v1.5"
        print(f"玩具模式：加载 {model_name} (HF_ENDPOINT={os.environ['HF_ENDPOINT']}) ...")
        embed_model = SentenceTransformer(model_name, device=str(device))
        bank, train_queries, teacher_probs, test_query_text, test_query_vec = build_toy_environment(embed_model)
        print(f"--- [阶段 1] 玩具记忆库：{len(bank)} 条记忆，{len(train_queries)} 条蒸馏样本 ---")
    else:
        from real_dataset import DEFAULT_DATA_DIR, build_real_environment as build_real_env

        data_dir = args.data_dir or DEFAULT_DATA_DIR
        print(f"真实语料模式：从 {data_dir} 读取（无需重新编码，向量已是 BGE-1024）")
        environ = build_real_env(
            data_dir=data_dir, library_size=args.library, num_train=args.train,
            num_val=args.val, n_clusters=args.clusters,
        )
        bank = environ.bank
        train_queries = environ.train_queries
        teacher_probs = environ.train_teacher
        test_query_text = environ.test_query_text
        test_query_vec = environ.test_query_vec
        # 直接 `python tran_router_v4.py` 时本模块叫 __main__，而 real_dataset 里
        # `from tran_router_v4 import TOPIC_NAMES` 拿到的是**另一个模块实例**的字典。
        # 不同步的话主题名会显示成旧的「Python代码规范 / 哲学鸡汤」，惩罚改的也是另一份温度表。
        import sys as _sys

        _core = _sys.modules.get("tran_router_v4")
        if _core is not None:
            TOPIC_NAMES.update(_core.TOPIC_NAMES)
            TOPIC_T_SEM_STATE.update(_core.TOPIC_T_SEM_STATE)

        st = environ.stats
        print(f"--- [阶段 1] 真实记忆库：{len(bank)} 条（全量唯一 {st['distinct_memories_total']}）---")
        print(f"    训练 {st['n_train']} / 验证 {st['n_val']} 条 query | "
              f"teacher 原始熵 {st['teacher_entropy_raw']:.3f} -> 落库后 {st['teacher_entropy_mean']:.3f}")
        print("    语义簇: " + " | ".join(f"#{i} {n}" for i, n in environ.topic_names.items()))

    print(f"测试 Query: 「{test_query_text[:60]}」")

    # 3. 实例化 V6.0 微专家 MoE 双塔路由器
    dim = bank.embed_dim
    router = DualTowerTranRouter(input_dim=dim, proj_dim=128, logit_scale=8.0, n_experts=2).to(device)
    legacy = LegacyDualTowerRouter(input_dim=dim, proj_dim=128, logit_scale=8.0).to(device)
    n_params = sum(p.numel() for p in router.parameters())
    n_legacy = sum(p.numel() for p in legacy.parameters())
    print(f"--- [阶段 1.5] 微专家 MoE 双塔：{n_params:,} 参数 "
          f"（V4.0 单层双塔 {n_legacy:,}，{n_params / n_legacy:.1f}×）---")
    print_vram_usage("加载双塔路由器后")

    train_distillation(router, bank, train_queries, teacher_probs, epochs=args.epochs, lr=3e-3)

    usage = router.expert_usage()
    if usage:
        for layer_i, row in enumerate(usage, start=1):
            print(f"[专家分工] MoE 第 {layer_i} 层门控均值: " + " | ".join(
                f"专家{chr(65 + j)}={w:.3f}" for j, w in enumerate(row)))

    # 4. A/B 对比测试
    sampled_a, probs_a, rewritten_a = dual_temp_infer(
        router, test_query_vec, bank, T_sem=0.1, T_ret=0.1, num_samples=3
    )
    print_scenario_report(
        "场景 A：极其严谨模式", sampled_ids=sampled_a, probs=probs_a, bank=bank,
        num_rewrites=rewritten_a.shape[0], T_sem=0.1, T_ret=0.1,
    )
    test_topic_id = int(bank.items[sampled_a[0]].topic_id)
    TOPIC_T_SEM_STATE.setdefault(test_topic_id, 0.5)

    # 场景 B：极度发散 (T_sem=0.9, T_ret=0.9)
    TOPIC_T_SEM_STATE[test_topic_id] = 0.9
    t_sem_b = TOPIC_T_SEM_STATE[test_topic_id]
    t_ret_b = 0.9
    sampled_b, probs_b, rewritten_b = dual_temp_infer(
        router, test_query_vec, bank, T_sem=t_sem_b, T_ret=t_ret_b, num_samples=3
    )
    print_scenario_report(
        "场景 B：极度发散模式（惩罚前）", sampled_ids=sampled_b, probs=probs_b, bank=bank,
        num_rewrites=rewritten_b.shape[0], T_sem=t_sem_b, T_ret=t_ret_b,
    )

    # 5. 模拟场景 B 下收到差评，触发双层惩罚
    print("\n================ 触发场景 B 双层惩罚 (reward = -1.0) ================")
    rl_optimizer = torch.optim.SGD(router.parameters(), lr=5e-2)
    dual_penalize(
        router=router, optimizer=rl_optimizer, topic_id=test_topic_id,
        rewritten_queries=rewritten_b, bank=bank, selected_memory_indices=sampled_b,
        reward=-1.0, T_ret=t_ret_b, t_sem_step=0.35, utility_lr=0.8,
    )

    updated_t_sem = TOPIC_T_SEM_STATE[test_topic_id]
    sampled_b_after, probs_b_after, rewritten_b_after = dual_temp_infer(
        router, test_query_vec, bank, T_sem=updated_t_sem, T_ret=t_ret_b, num_samples=3
    )
    print_scenario_report(
        "场景 B：双层惩罚后再次推理", sampled_ids=sampled_b_after, probs=probs_b_after, bank=bank,
        num_rewrites=rewritten_b_after.shape[0], T_sem=updated_t_sem, T_ret=t_ret_b,
    )

    before_sum = sum(probs_b[i].item() for i in sampled_b)
    after_sum = sum(probs_b_after[i].item() for i in sampled_b)
    print("\n================ 惩罚前后量化对比总结 ================")
    print(f"1. 第一层策略 (主题#{test_topic_id} {TOPIC_NAMES.get(test_topic_id)} T_sem): "
          f"{t_sem_b:.2f} -> {updated_t_sem:.2f}")
    print(f"2. 第二层策略 (原抽中记忆 {sampled_b} 总抽中概率): {before_sum * 100:.2f}% -> {after_sum * 100:.2f}%")
    for idx in sampled_b:
        print(f"   - ID {idx:3d} | 效用: +0.00 -> {bank.items[idx].utility:+.2f} | "
              f"抽中概率: {probs_b[idx].item() * 100:5.2f}% -> {probs_b_after[idx].item() * 100:5.2f}% | "
              f"{bank.items[idx].text[:60]}")

    # 6. V6.0 类脑遗忘与赫布唤醒实验
    run_forgetting_and_wake_demo(bank, test_idx=sampled_b[0])

    print_vram_usage("执行完毕后")


if __name__ == "__main__":
    main()

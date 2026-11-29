"""
Tran-Transformer V3.0: 双层温度 + 双层惩罚端到端概率记忆路由架构
======================================================================
在 V2.0 双塔动态路由的基础上，升级为 V3.0「双层温度 + 双层惩罚」机制：
1. 第一层温度 (T_sem) —— 语义重写与发散：
   - 低温 (如 0.1) 返回原始 Query 向量，严谨对齐字面/主干意图；
   - 高温 (如 0.9) 在 Query 向量上叠加多组扰动生成 3 个衍生向量，模拟多角度联想，
     分别送入双塔路由器打分后取平均，作为记忆库的综合语义得分。
2. 第二层温度 (T_ret) —— 检索概率采样：
   - 基于综合得分，使用 Softmax(logits / T_ret) + torch.multinomial 抽取 3 条记忆，拒绝 Top-K。
3. 双层惩罚 (dual_penalize)：
   - 收到差评 (reward = -1.0) 时联动更新两层策略：
     * 第一层惩罚（语义层）：降低全局主题状态表 TOPIC_T_SEM_STATE[topic_id] 中的 T_sem，
       告诉系统“刚才的发散方向错了，下次收敛一点”；
     * 第二层惩罚（检索层）：扣减选中记忆的效用偏置 (utility)，并用 REINFORCE 策略梯度更新双塔网络权重。
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# 全局主题第一层温度状态表：记录每个主题当前的语义发散度 T_sem
TOPIC_T_SEM_STATE: Dict[int, float] = {
    0: 0.5,  # 主题 0：代码规范
    1: 0.5,  # 主题 1：RL 反馈
    2: 0.5,  # 主题 2：架构设计
    3: 0.5,  # 主题 3：创意灵感
}

TOPIC_NAMES: Dict[int, str] = {
    0: "代码规范",
    1: "RL反馈",
    2: "架构设计",
    3: "创意灵感",
}


def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证实验结果可复现。"""
    torch.manual_seed(seed)


# ==============================================================================
# 阶段 1：动态记忆库与蒸馏数据集构建
# ==============================================================================
@dataclass
class MemoryItem:
    """单条记忆元信息。"""
    description: str
    vector: torch.Tensor
    utility: float = 0.0  # 第二层运行时效用偏置 (MemRL 思路)


class DynamicMemoryBank:
    """支持运行时动态增删与效用更新的记忆库。"""

    def __init__(self, embed_dim: int) -> None:
        self.embed_dim = embed_dim
        self.items: List[MemoryItem] = []

    def add_memory(self, vector: torch.Tensor, description: str, utility: float = 0.0) -> int:
        """动态插入一条新记忆，无需改动路由器网络参数。"""
        if vector.shape != (self.embed_dim,):
            raise ValueError(f"向量维度应为 ({self.embed_dim},)，实际收到 {tuple(vector.shape)}")
        self.items.append(MemoryItem(description=description, vector=vector.detach().clone(), utility=utility))
        return len(self.items) - 1

    def get_matrix(self) -> torch.Tensor:
        """返回形状为 (N, embed_dim) 的记忆向量矩阵。"""
        return torch.stack([item.vector for item in self.items], dim=0)

    def get_utilities(self) -> torch.Tensor:
        """返回形状为 (N,) 的记忆效用权重张量。"""
        return torch.tensor([item.utility for item in self.items], dtype=torch.float32)

    def update_utility(self, indices: Sequence[int], delta: float) -> None:
        """原地修改指定记忆条目的效用权重。"""
        for idx in indices:
            self.items[int(idx)].utility += float(delta)

    def __len__(self) -> int:
        return len(self.items)


def build_synthetic_environment(
    embed_dim: int = 128,
    num_topics: int = 4,
    num_train_queries: int = 48,
) -> Tuple[DynamicMemoryBank, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    构建包含 4 个隐含语义主题的模拟记忆库与强模型蒸馏数据集。
    """
    topic_prototypes = F.normalize(torch.randn(num_topics, embed_dim), p=2, dim=-1)

    bank = DynamicMemoryBank(embed_dim=embed_dim)
    initial_specs = [
        (0, "记忆#0 [代码规范] PyTorch 模型前向传播避免就地修改张量"),
        (0, "记忆#1 [代码规范] 使用 F.normalize 统一双塔向量模长"),
        (0, "记忆#2 [代码规范] 训练循环中用 zero_grad(set_to_none=True)"),
        (1, "记忆#3 [RL反馈] REINFORCE 策略梯度用 -reward * log_prob 更新"),
        (1, "记忆#4 [RL反馈] 结合效用 Q 值可快速屏蔽长期误导性记忆"),
        (2, "记忆#5 [架构设计] 两阶段漏斗：粗排缩小范围 + 概率路由精排"),
        (2, "记忆#6 [架构设计] 双塔点积支持动态扩库，避免固定分类头"),
        (2, "记忆#7 [架构设计] 事实类问答应调低温度参数 T 抑制幻觉"),
        (3, "记忆#8 [创意灵感] 借鉴人脑发散联想，偶尔引入弱相关跨界记忆"),
        (3, "记忆#9 [创意灵感] 高温采样有助于打破信息茧房产生新思路"),
    ]

    memory_topics: List[int] = []
    for topic_id, desc in initial_specs:
        vec = F.normalize(topic_prototypes[topic_id] + 0.25 * torch.randn(embed_dim), p=2, dim=-1)
        bank.add_memory(vec, desc)
        memory_topics.append(topic_id)

    queries: List[torch.Tensor] = []
    teacher_dists: List[torch.Tensor] = []
    memory_topic_tensor = torch.tensor(memory_topics)

    for i in range(num_train_queries):
        primary_topic = i % num_topics
        secondary_topic = (primary_topic + 1) % num_topics

        q_vec = (
            0.85 * topic_prototypes[primary_topic]
            + 0.15 * topic_prototypes[secondary_topic]
            + 0.20 * torch.randn(embed_dim)
        )
        q_vec = F.normalize(q_vec, p=2, dim=-1)
        queries.append(q_vec)

        weights = torch.full((len(bank),), 0.01, dtype=torch.float32)
        weights[memory_topic_tensor == primary_topic] = 1.0
        secondary_indices = torch.where(memory_topic_tensor == secondary_topic)[0]
        weights[secondary_indices[0]] = 0.25
        teacher_dists.append(weights / weights.sum())

    return bank, torch.stack(queries, dim=0), torch.stack(teacher_dists, dim=0), topic_prototypes


# ==============================================================================
# 阶段 2：双塔路由网络 DualTowerTranRouter
# ==============================================================================
class DualTowerTranRouter(nn.Module):
    """双塔概率记忆路由器：Q @ M.T 计算相关性，支持记忆库任意动态扩展。"""

    def __init__(self, input_dim: int = 128, proj_dim: int = 64, logit_scale: float = 8.0) -> None:
        super().__init__()
        self.query_tower = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, proj_dim),
        )
        self.memory_tower = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, proj_dim),
        )
        self.logit_scale = logit_scale

    def forward(
        self,
        queries: torch.Tensor,
        memory_matrix: torch.Tensor,
        utilities: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        参数:
            queries: (B, input_dim) 或 (input_dim,)
            memory_matrix: (N, input_dim)
            utilities: (N,) 可选记忆效用偏置
        返回:
            logits: (B, N) 或 (N,)
        """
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
    router: DualTowerTranRouter,
    bank: DynamicMemoryBank,
    train_queries: torch.Tensor,
    teacher_probs: torch.Tensor,
    epochs: int = 120,
    lr: float = 3e-3,
) -> None:
    """使用 KL 散度将强模型的偏好分布蒸馏给双塔路由器。"""
    optimizer = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
    memory_matrix = bank.get_matrix()

    router.train()
    print("--- [阶段 2] 双塔路由器 KL 散度知识蒸馏训练 ---")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = router(train_queries, memory_matrix)
        log_probs = F.log_softmax(logits, dim=-1)
        loss = kl_loss_fn(log_probs, teacher_probs)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 30 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | KL Distillation Loss: {loss.item():.4f}")


# ==============================================================================
# V3.0 核心升级：第一层语义重写 + 第二层检索采样 + 双层惩罚
# ==============================================================================
def simulate_semantic_rewrite(
    query_vec: torch.Tensor,
    T_sem: float,
    num_rewrites: int = 3,
    low_temp_threshold: float = 0.2,
    noise_strength: float = 0.55,
) -> torch.Tensor:
    """
    第一层温度 (T_sem)：语义重写与发散。
    - 当 T_sem 极低（<= 0.2，如 0.1）时：不发散，直接返回原始 query_vec（形状 (1, D)），代表精准理解意图。
    - 当 T_sem 较高（> 0.2，如 0.8/0.9）时：在 query_vec 基础上叠加受 T_sem 缩放的多组随机扰动，
      生成 3 个衍生向量（形状 (3, D)），模拟模型对用户意图的“多种联想方向”。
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
    router: DualTowerTranRouter,
    rewritten_queries: torch.Tensor,
    bank: DynamicMemoryBank,
    agg: str = "mean",
) -> torch.Tensor:
    """
    将第一层产出的 1 个或 3 个衍生向量分别送入双塔路由器打分，
    然后对多个视角的得分取平均（或最大值），作为这一轮记忆库的最终得分。
    """
    per_view_logits = router(
        rewritten_queries,
        bank.get_matrix(),
        utilities=bank.get_utilities(),
    )  # 形状: (K, N)
    if agg == "max":
        return per_view_logits.max(dim=0).values
    return per_view_logits.mean(dim=0)


@torch.no_grad()
def dual_temp_infer(
    router: DualTowerTranRouter,
    query_vec: torch.Tensor,
    bank: DynamicMemoryBank,
    T_sem: float,
    T_ret: float,
    num_samples: int = 3,
) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
    """
    双层温度联合推理：
    1. 第一层用 T_sem 做语义重写，得到衍生向量并聚合双塔得分；
    2. 第二层用 T_ret 做 Softmax + torch.multinomial 概率采样（拒绝 Top-K）。
    返回: (抽中的记忆 ID 列表, 概率分布, 本轮使用的衍生 Query 张量)
    """
    router.eval()
    rewritten_queries = simulate_semantic_rewrite(query_vec, T_sem=T_sem)
    final_logits = compute_dual_layer_logits(router, rewritten_queries, bank, agg="mean")
    probs = F.softmax(final_logits / T_ret, dim=-1)
    sampled_indices = torch.multinomial(probs, num_samples=num_samples, replacement=False)
    return sampled_indices.tolist(), probs, rewritten_queries


def dual_penalize(
    router: DualTowerTranRouter,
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
) -> Dict[str, float]:
    """
    双层惩罚机制 (Dual Penalty)：当收到差评 (reward < 0) 时联动更新两层策略。
    1. 第一层惩罚（语义层）：降低全局状态字典 TOPIC_T_SEM_STATE[topic_id] 中的 T_sem，
       抑制无效或跑偏的语义发散。
    2. 第二层惩罚（检索层）：扣减选中记忆的 utility，并用 REINFORCE 策略梯度更新双塔网络权重。
    """
    # --- 第一层惩罚：调整该主题下次的语义发散温度 T_sem ---
    old_t_sem = TOPIC_T_SEM_STATE[topic_id]
    new_t_sem = max(min_t_sem, min(max_t_sem, old_t_sem + t_sem_step * reward))
    TOPIC_T_SEM_STATE[topic_id] = round(new_t_sem, 4)

    # --- 第二层惩罚 A：原地扣减选中记忆的效用偏置 (utility) ---
    old_utilities = [bank.items[idx].utility for idx in selected_memory_indices]
    bank.update_utility(selected_memory_indices, delta=utility_lr * reward)
    new_utilities = [bank.items[idx].utility for idx in selected_memory_indices]

    # --- 第二层惩罚 B：REINFORCE 策略梯度更新双塔网络权重 ---
    with torch.no_grad():
        params_before = [p.detach().clone() for p in router.parameters()]

    router.train()
    optimizer.zero_grad(set_to_none=True)
    final_logits = compute_dual_layer_logits(router, rewritten_queries, bank, agg="mean")
    log_probs = F.log_softmax(final_logits / T_ret, dim=-1)

    idx_tensor = torch.tensor(list(selected_memory_indices), dtype=torch.long)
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

    return {
        "old_t_sem": old_t_sem,
        "new_t_sem": TOPIC_T_SEM_STATE[topic_id],
        "pg_loss": pg_loss.item(),
        "weight_delta_l2": weight_delta_l2,
    }


def print_scenario_report(
    title: str,
    sampled_ids: Sequence[int],
    probs: torch.Tensor,
    bank: DynamicMemoryBank,
    num_rewrites: int,
    T_sem: float,
    T_ret: float,
) -> None:
    """打印单次推理场景的衍生向量数、完整概率分布与抽中结果。"""
    print(f"\n================ {title} ================")
    print(f"参数配置: T_sem={T_sem:.2f} (生成 {num_rewrites} 个语义视角向量) | T_ret={T_ret:.2f}")
    sampled_set = set(sampled_ids)
    for idx, p in enumerate(probs.tolist()):
        mark = " <-- [抽中]" if idx in sampled_set else ""
        print(
            f"  ID {idx:2d} | 概率: {p * 100:6.2f}% | 效用: {bank.items[idx].utility:+.2f} | "
            f"{bank.items[idx].description}{mark}"
        )
    print(f">>> 本轮 torch.multinomial 抽中的 3 条记忆 ID: {list(sampled_ids)}")


def main() -> None:
    set_seed(42)

    # 1. 构建环境并完成知识蒸馏
    bank, train_queries, teacher_probs, topic_prototypes = build_synthetic_environment()
    print(f"--- [阶段 1] 初始记忆库构建完成（{len(bank)} 条记忆，{len(train_queries)} 条蒸馏样本）---")

    router = DualTowerTranRouter(input_dim=128, proj_dim=64, logit_scale=8.0)
    train_distillation(router, bank, train_queries, teacher_probs, epochs=120, lr=3e-3)

    # 动态热插拔两条新记忆，验证双塔扩展性
    bank.add_memory(
        F.normalize(topic_prototypes[2] + 0.15 * torch.randn(128), p=2, dim=-1),
        "记忆#10 [动态新增-架构] 离线蒸馏+在线效用更新构成双闭环",
    )
    bank.add_memory(
        F.normalize(topic_prototypes[3] + 0.15 * torch.randn(128), p=2, dim=-1),
        "记忆#11 [动态新增-灵感] 用随机性替代死板规则激发跨域联想",
    )
    print(f"--- [动态扩库] 已热插入 2 条记忆，当前总数: {len(bank)} ---")

    # 构造测试 Query：属于主题 2（架构设计），夹带轻微主题 3（创意灵感）
    test_topic_id = 2
    test_query = F.normalize(
        0.85 * topic_prototypes[test_topic_id] + 0.15 * topic_prototypes[3] + 0.10 * torch.randn(128),
        p=2,
        dim=-1,
    )

    # ==========================================================================
    # A/B 对比测试
    # ==========================================================================
    # 场景 A：极其严谨 (T_sem=0.1, T_ret=0.1)
    sampled_a, probs_a, rewritten_a = dual_temp_infer(
        router, test_query, bank, T_sem=0.1, T_ret=0.1, num_samples=3
    )
    print_scenario_report(
        "场景 A：极其严谨模式",
        sampled_ids=sampled_a,
        probs=probs_a,
        bank=bank,
        num_rewrites=rewritten_a.shape[0],
        T_sem=0.1,
        T_ret=0.1,
    )

    # 场景 B：极度发散 (T_sem=0.9, T_ret=0.9)
    TOPIC_T_SEM_STATE[test_topic_id] = 0.9
    t_sem_b = TOPIC_T_SEM_STATE[test_topic_id]
    t_ret_b = 0.9
    sampled_b, probs_b, rewritten_b = dual_temp_infer(
        router, test_query, bank, T_sem=t_sem_b, T_ret=t_ret_b, num_samples=3
    )
    print_scenario_report(
        "场景 B：极度发散模式（惩罚前）",
        sampled_ids=sampled_b,
        probs=probs_b,
        bank=bank,
        num_rewrites=rewritten_b.shape[0],
        T_sem=t_sem_b,
        T_ret=t_ret_b,
    )

    # ==========================================================================
    # 模拟场景 B 下收到差评，触发双层惩罚 (dual_penalize)
    # ==========================================================================
    print("\n================ 触发场景 B 双层惩罚 (reward = -1.0) ================")
    rl_optimizer = torch.optim.SGD(router.parameters(), lr=5e-2)
    dual_penalize(
        router=router,
        optimizer=rl_optimizer,
        topic_id=test_topic_id,
        rewritten_queries=rewritten_b,
        bank=bank,
        selected_memory_indices=sampled_b,
        reward=-1.0,
        T_ret=t_ret_b,
        t_sem_step=0.35,
        utility_lr=0.8,
    )

    # 使用惩罚后更新的 TOPIC_T_SEM_STATE[test_topic_id] + 惩罚后效用与权重，再次执行推理验证
    updated_t_sem = TOPIC_T_SEM_STATE[test_topic_id]
    sampled_b_after, probs_b_after, rewritten_b_after = dual_temp_infer(
        router, test_query, bank, T_sem=updated_t_sem, T_ret=t_ret_b, num_samples=3
    )
    print_scenario_report(
        "场景 B：双层惩罚后再次推理",
        sampled_ids=sampled_b_after,
        probs=probs_b_after,
        bank=bank,
        num_rewrites=rewritten_b_after.shape[0],
        T_sem=updated_t_sem,
        T_ret=t_ret_b,
    )

    before_sum = sum(probs_b[i].item() for i in sampled_b)
    after_sum = sum(probs_b_after[i].item() for i in sampled_b)
    print("\n================ 惩罚前后量化对比总结 ================")
    print(f"1. 第一层策略 (主题#{test_topic_id} T_sem 状态): {t_sem_b:.2f} -> {updated_t_sem:.2f}")
    print(
        f"2. 第二层策略 (原抽中记忆 {sampled_b} 总抽中概率): "
        f"{before_sum * 100:.2f}% -> {after_sum * 100:.2f}%"
    )
    for idx in sampled_b:
        print(
            f"   - ID {idx:2d} | 效用: +0.00 -> {bank.items[idx].utility:+.2f} | "
            f"抽中概率: {probs_b[idx].item() * 100:5.2f}% -> {probs_b_after[idx].item() * 100:5.2f}%"
        )


if __name__ == "__main__":
    main()

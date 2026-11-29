<div align="center">

# Tran-Transformer

### A brain-inspired memory router that **forgets**, **wakes up**, and **learns from being wrong**

### 会遗忘 · 会顿悟 · 会被差评打醒的记忆路由器

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Status](https://img.shields.io/badge/Status-PoC-orange)]()
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

*Retrieval shouldn't be a fixed cosine. It should be a living thing — with memory decay, sudden insight, and pain avoidance.*

*检索不该是一条固定的余弦相似度，而该是个活物：会淡忘、会灵光一现、会记住疼。*

</div>

---

## 📸 Demo

![Dashboard](docs/demo-dashboard.png)

> *实拍：240 条真实私有记忆在面板上运行。ID 89 刚从深睡区 `-1.00` 被一次偶然命中唤醒到 `+2.80`（绿色脉冲条），左侧是概率分布，右上是抽中的真实文本与实时日志。*

<!--
  放你自己的截图：
  1. 把网页截图存成 docs/demo-dashboard.png（覆盖同名文件即可）
  2. 想加更多图，在下面继续写：![xxx](docs/your-shot.png)
  建议尺寸 1440×900 或整页长图，深色主题效果最好。
-->

<!-- ![Memory bank view](docs/demo-memory.png) -->

---

## 💡 What is this? / 这是什么？

**EN** — Most RAG pipelines retrieve with a frozen similarity metric. Tran-Transformer treats each memory as a *living item with a utility score*: it decays when unused (**forgetting**), it spikes when a long-dormant item happens to be retrieved and judged useful (**Hebbian wake-up**), and it gets pushed down when the user rejects a result (**RL penalty**). Retrieval itself is *probabilistic, not top-k* — governed by two temperatures: one on the semantic side, one on the retrieval side.

**中文** — 绝大多数 RAG 用一条固定的相似度函数做检索。Tran-Transformer 把每条记忆当成**带寿命的活体**：闲置就衰减（**遗忘**），沉底很久的记忆被偶然捞中且被判定有用就暴涨（**赫布唤醒**），被用户打差评就往下压（**强化学习惩罚**）。检索本身也**不是 top-k，而是概率采样**——由两层温度控制：一层管语义发散，一层管检索锐度。

---

## ✨ Core Features / 核心特性

| | Feature | 中文说明 | Code |
|---|---|---|---|
| 🕯️ | **Forgetting curve** | 遗忘曲线：效用按轮次向 0 收敛，线性/指数两种模式，且**不会越过 0 反号** | `DynamicMemoryBank.decay_utilities()` |
| ⚡ | **Hebbian wake-up** | 赫布唤醒：沉睡记忆（`utility < -0.5`）被正反馈命中后 `old×0.2 + delta×3.0`，一步刻进 DNA | `DynamicMemoryBank.update_utility()` |
| 🌡️ | **Dual temperature** | 双层温度：`T_sem` 控制语义重写发散（1→3 个视角），`T_ret` 控制检索 softmax 锐度 | `simulate_semantic_rewrite()` / `dual_temp_infer()` |
| 🎯 | **RL penalty** | 强化学习惩罚：差评同时下调主题温度 + 扣减记忆效用 + REINFORCE 更新双塔权重 | `dual_penalize()` |
| 🧩 | **Micro-MoE towers** | MoE 微专家双塔：每塔 2 层 × 2 个 GELU 专家 + 软门控 + 残差 + LayerNorm，门控权重可直接观测 | `MicroMoEBlock` / `MoETower` |
| 📈 | **Dynamic memory bank** | 动态扩库：双塔输出与记忆库解耦，`add_memory()` 即可热插拔，不用改输出维度、不用重训 | `DynamicMemoryBank.add_memory()` |
| 🏷️ | **Auto topic discovery** | 语义簇自动发现：余弦 k-means + 簇内过表达 bigram 命名，无需人工标主题 | `cluster_memories()` |
| 📊 | **Live dashboard** | 深色极客面板：效用双向条、沉睡高亮、唤醒脉冲、专家分工条、实时终端日志 | `dashboard.html` |

---

## 🚀 Quick Start / 快速开始

### 0. 环境要求

Python 3.10+，建议有 GPU（CPU 也能跑，慢一些）。

```bash
git clone https://github.com/<your-name>/tran-transformer.git
cd tran-transformer
pip install -r requirements.txt
```

### 1. 三十秒跑起来（不需要任何数据）

```bash
python app.py --toy
```

打开 <http://127.0.0.1:5000> —— 会用 **10 条内置记忆**跑完整链路：
KL 蒸馏 → 双层温度采样 → 双层惩罚 → 遗忘衰减 → 赫布唤醒。
首次运行会自动下载 `BAAI/bge-small-zh-v1.5`（约 95MB，已内置 hf-mirror 镜像）。

> Windows 用户也可以直接双击 `run_panel.cmd`。

### 2. 接自己的真实语料

把数据准备成这三个文件，放进 `router_dataset/`：

| 文件 | 形状 | 含义 |
|---|---|---|
| `all_query_vecs.pt` | `[N, D]` | 每条 query 的向量（D=1024 或 512） |
| `all_memory_vecs.pt` | `[N, K, D]` | 每条 query 的 K 个候选记忆向量 |
| `all_teacher_probs.pt` | `[N, K]` | 强模型对这 K 个候选的偏好概率（每行和为 1） |
| `meta.json` | — | 需含 `queries` 与 `candidates[][].text` |

> **想看每个字段的精确语义、自己造数据的完整教程、六条不能破的不变量 → [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md)**
>
> 里面有：三个 `.pt` 的 shape/dtype 规格、`meta.json` 逐字段表、`auto_data_agent.py` 四步教程、
> 30 行手搓数据集的脚本（已验证可跑）、自检脚本、报错对照表。

```bash
python app.py                    # 面板：自动选 240 条入库、200/165 切分
python tran_router_v4.py         # 命令行：打印 ⚡ 赫布唤醒日志、双层温度对比
python tran_router_v4.py --toy   # 回到 10 条演示
```

### 3. 跑 A/B 基准

```bash
python bench_ab_real.py --steps 1500 --seeds 2 --label both --sweep
```

产出 `bench_ab_real.json`：BGE / 单层双塔 / MoE 双塔 / 残差版，双标签 + 数据量扫描，
指标为 `val_KL`、池内 `hit@1/@3`、`MRR`、`best@step`、`ms/step`。

### 常用参数（环境变量）

```bash
ROUTER_LIBRARY=240      # 记忆库条数
ROUTER_TRAIN=200        # 训练 query 数
ROUTER_CLUSTERS=6       # 语义簇数量
ROUTER_EPOCHS=1200      # 蒸馏步数
ROUTER_DATA_DIR=...     # 自定义 router_dataset 路径
PORT=5000               # 面板端口
```

---

## 🧠 How it works / 工作原理

```
        Query ──► BGE ──►┐
                          │  T_sem: 低温=原向量 / 高温=1→3 个扰动视角
                          ▼
                 ┌─────────────────┐
                 │  Query Tower    │  微专家 MoE ×2 层
                 └────────┬────────┘
                          │  点积 × logit_scale
                 ┌────────▼────────┐
                 │  Memory Tower   │  逐记忆出向量（不池化）
                 └────────┬────────┘
                          ▼
              logits + utility 偏置
                          │
                softmax(logits / T_ret)   ◄── T_ret: 检索锐度
                          │
              torch.multinomial 抽 3 条   ◄── 不是 top-k
                          │
        ┌─────────────────┴─────────────────┐
   用户好评 (reward=+1)                用户差评 (reward=-1)
   utility += δ                        utility += δ
   沉睡项 → 赫布唤醒 ⚡                  T_sem ↓ / REINFORCE 更新权重
                                      → decay_utilities() 继续遗忘
```

**关键设计取舍**：双塔不共享参数、记忆塔不池化（每条记忆独立出向量），
这样新增记忆时只扩 `bank`，输出层维度不变 —— 这就是"动态扩库"能成立的原因。

---

## ⚠️ Honest Limitations / 诚实的局限

**这是 PoC，不是能上生产的东西。** 以下问题我们自己在测试里就撞到了，写出来比藏起来有用。

### 1. 记忆库覆盖不到时，系统不会说"我不知道"

面板上有一个反复被问到的现象：问「为什么宋太祖要杯酒释兵权」，
返回的是「癌细胞为什么会转移」「热水泡脚可以改善局部血液循环」「可可在加纳被誉为绿色的金子」。

**这不是排序错了，是库里根本没有答案。** 240 条记忆全是养殖 / 医学 / 编程 / 百科，
没有任何历史语料。系统被设计成"永远返回 top-3"，**没有置信度门槛、没有拒答**——
所以在没有正确答案的情况下，它只能把最不像错的挑出来给你，并且给一个看起来很自信的概率（实测 99.62%）。

这才是最危险的地方：**错的不是排序，是"自信地给出无关内容"这个行为本身**。

### 2. 实测：BGE 余弦已经接近上限，双塔是在做减法

240 条真实记忆 / 200 训练 / 165 验证，同一 seed、同一 lr、同一步数（soft 标签）：

| 模型 | 参数量 | val_KL | hit@1 | hit@3 | MRR | best@ |
|---|---|---|---|---|---|---|
| **BGE 余弦（不训练）** | 0 | **3.489** | **0.921** | 0.994 | **0.955** | — |
| 单层双塔 | 590,592 | 5.090 | 0.364 | 0.933 | 0.631 | 0 |
| MoE 双塔 | 4,996,872 | 5.180 | 0.424 | 0.936 | 0.665 | 0 |
| 残差 + 单层 | 590,593 | 5.146 | 0.482 | 0.952 | 0.710 | 0 |
| 残差 + MoE | 4,996,873 | 5.656 | 0.518 | 0.976 | 0.732 | 0 |

hard 标签下（验证集 59 条）结论一致：BGE `hit@1 0.898 / hit@3 1.000`，
残差 + 单层 0.644，单层 0.449，MoE 0.398。

三条硬结论：

1. **BGE 余弦 hit@3 ≈ 100%**，hit@1 0.90–0.92。这个任务上它几乎已经做到头了。
2. **所有路由器都显著劣于 BGE**（-25pp 到 -56pp，95% CI ±8.4~14.9pp，全部显著）。
   训练越久越差——`best@=0` 意味着验证集最优权重就是"不训练"。
3. **MoE 的 8.5 倍参数没有稳定收益**：soft 下 +6pp、hard 下 -5.1pp，方向不一致且都不显著；
   单步耗时 3.3×，`val_KL` 一律更差。

一句话：**数据不够时，蒸馏是在用 200 条样本教模型忘掉 BGE 已经学会的东西。**

### 3. 一个差点毁掉整个结论的 bug（公开处刑）

上面这组数字，和早期版本差了一倍。原因是一个索引错误：

记忆库需要记"这条记忆首次出现在哪个位置"来取向量。早期实现只存了 `query_id`，
取值写成 `mem_vecs[qid, 0]` —— **永远读第 0 个候选**，而该记忆可能出现在第 3 个位置。
后果是**整个记忆库的文本和向量错位**：面板上显示「热水泡脚」，实际打分用的是「癌细胞转移」的向量。

它不报错、不崩溃，只是让检索结果看起来像"模型幻觉"。修完之后：

```
记忆库 240 条 | 自匹配 top1 1.000 | bank 向量 vs 该文本所有出现位置 的最小余弦 = 1.00000
```

**自检方法**：拿记忆库里每条向量当 query 去检索它自己，top-1 命中率应接近 1.0。
低于 0.95 就是错位了。这条已写进 [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md#4-六条不变量踩过坑才写的)。

### 4. 其他

- 只在中文语料上验证过；英文效果未知。
- 语义簇命名靠 bigram 统计，簇内仍会混杂（编程对话和百科问答可能被划到一起）。
- `--label hard` 模式下验证集只剩 59 条，那组数字只能看趋势。
- 单机、单进程、内存态，没有持久化 —— 重启后所有效用归零。
- 训练集只有 200 条、输出空间有 240 类，模型可以轻松"背下"训练集（train_KL 能降到 0.09）。

### 3. 其他

- 只在中文语料上验证过；英文效果未知。
- 语义簇命名靠 bigram 统计，簇内仍会混杂（编程对话和百科问答可能被划到一起）。
- `--label hard` 模式下验证集只剩 59 条，那组数字只能看趋势。
- 单机、单进程、内存态，没有持久化 —— 重启后所有效用归零。

---

## 🗺️ Roadmap

- [x] **v0.1** 双层温度 + 双层惩罚 + 双塔路由（V3–V4）
- [x] **v0.2** 类脑机制：遗忘衰减 / 赫布唤醒 / 微专家 MoE（V6.0）
- [x] **v0.3** 真实语料接入、240 条记忆库、同口径 A/B 基准（V6.1 / 当前 PoC）
- [ ] **v0.4 — DeepSeek API 高纯度蒸馏**（下一步重点）
  用 DeepSeek 做 teacher：输出 **0/1/2 三档硬标签 + 一句判断理由**，
  替代现在这种"0–10 分全谱 → softmax 后接近均匀"的软标签。
  目标：把 teacher 熵从 1.988 压到 0.5 以下，让梯度有方向。
- [ ] **v0.5 — 数据清洗管道**
  主题分类过滤、近似去重、低信息量片段剔除、事实性打分，
  从源头消掉「宋太祖 ↔ 泡脚」这类漂移。
- [ ] **v0.6 — 扩库到 1k–5k + 残差路由默认开启**
  `logits = s·cos + α·tower`，`α` 初始 0，保证**不劣于** BGE 再做增量修正
  （当前实测：残差版能把"破坏"从 -55pp 收窄到 -44pp，但仍未击败 BGE）。
- [ ] **v0.7 — 持久化与多进程**
  效用值落盘、记忆库热更新、面板支持多会话。

---

## 📁 Project Structure

```
tran-transformer/
├── tran_router_v4.py     # 核心：双塔 + MoE + 双层温度/惩罚 + 类脑记忆库（文件名保留以兼容旧调用）
├── real_dataset.py       # 真实语料桥接：去重 → 簇配额 → 贪心覆盖 → 归一化 → 语义簇命名
├── bench_ab_real.py      # A/B 基准：BGE / 单层 / MoE / 残差，双标签 + 数据量扫描
├── app.py                # Flask 面板后端（真实语料 / --toy 双模式）
├── dashboard.html        # 深色监控面板（240 条列表增量渲染 + 内滚 + 有信号置顶）
├── tran_router_demo.py   # V3.0 历史原型，仅作存档，不参与当前流程
├── docs/
│   ├── demo-dashboard.png
│   └── DATA_FORMAT.md    # ★ 数据格式 + auto_data_agent.py 生成教程
├── run_panel.cmd         # Windows 一键启动面板
└── run_bench.cmd         # Windows 一键跑 A/B
```

---

## 📄 License

[MIT](LICENSE) — 随便用，出了问题别找我。

## 🙏 Credits

- Embedding: [`BAAI/bge-small-zh-v1.5`](https://huggingface.co/BAAI/bge-small-zh-v1.5) / `bge-m3`
- 灵感来源：MemRL 式的效用偏置、Hebbian learning、MoE 软门控、REINFORCE

<div align="center">

**If this idea is interesting to you, star it — and tell me where the router fails.**
**如果这个思路有意思，点个 star；更重要的是告诉我它在哪儿翻车了。**

</div>

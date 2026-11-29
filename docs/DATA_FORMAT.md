# 数据格式与数据生成教程 / Data Format & How to Build Your Own

> 这份文档讲两件事：
> ① `router_dataset/` 里那三个 `.pt` 和一个 `json` 到底是什么；
> ② 怎么用 `auto_data_agent.py` 从**你自己的**聊天记录里生成它们。
>
> 本文档面向想接自己私有语料的人。仓库里**不包含任何数据**（`router_dataset/` 与 `chat_logs/` 都在 `.gitignore` 里）。

---

## 目录

- [1. 目录结构](#1-目录结构)
- [2. 三个 .pt 的精确规格](#2-三个-pt-的精确规格)
- [3. meta.json 字段表](#3-metajson-字段表)
- [4. 六条不变量（踩过坑才写的）](#4-六条不变量踩过坑才写的)
- [5. 用 auto_data_agent.py 生成数据](#5-用-auto_data_agentpy-生成数据)
- [6. 接你自己的数据：三条路](#6-接你自己的数据三条路)
- [7. 自检脚本](#7-自检脚本)
- [8. 常见报错对照表](#8-常见报错对照表)

---

## 1. 目录结构

```
chat_logs/                        # 挖矿落盘根目录（默认 ~/Desktop/chat_logs）
├── mined/
│   ├── corpus.jsonl              # 归一化语料：{"q": query, "a": [正例片段...], "source": ...}
│   └── <source>/<file>.md        # 抽取出的原始对话（Markdown 回写，便于人工复查）
└── router_dataset/               # ★ 训练用的就是这个目录
    ├── all_query_vecs.pt         # [N, D]      float32
    ├── all_memory_vecs.pt        # [N, K, D]   float32
    ├── all_teacher_probs.pt      # [N, K]      float32，每行和 = 1
    └── meta.json                 # 形状 / 融合权重 / 候选原文 / 质量统计
```

项目默认从这里读：`real_dataset.DEFAULT_DATA_DIR`。
换位置用环境变量：

```bash
ROUTER_DATA_DIR=D:\my_data\router_dataset python app.py

# PowerShell
$env:ROUTER_DATA_DIR="D:\my_data\router_dataset"; python app.py
```

---

## 2. 三个 .pt 的精确规格

### `all_query_vecs.pt`

| 项 | 值 |
|---|---|
| shape | `[N, D]` |
| dtype | `torch.float32` |
| 含义 | 第 `i` 行的向量 = `meta["queries"][i]` 这句 query 的嵌入 |
| 是否需归一化 | 不强制。代码内部会自己 `F.normalize`，但建议存归一化后的 |

### `all_memory_vecs.pt`

| 项 | 值 |
|---|---|
| shape | `[N, K, D]` |
| dtype | `torch.float32` |
| 含义 | `[i][j]` = 第 `i` 条 query 的**第 j 个候选记忆**的嵌入 |
| 对齐要求 | **必须**与 `meta["candidates"][i][j]["text"]` 一一对应 |

⚠️ `K` 在整个张量里必须**固定**（不能有的 query 5 个候选、有的 10 个）。要变长就补到最大 K，用 mask 或重复填充。

### `all_teacher_probs.pt`

| 项 | 值 |
|---|---|
| shape | `[N, K]` |
| dtype | `torch.float32` |
| 含义 | 强模型对第 `i` 条 query 的 K 个候选的**偏好分布** |
| 硬约束 | 每行 `sum == 1.0`，且所有元素 `>= 0` |

这就是蒸馏的监督信号。它的**锐利程度决定一切**：

- 我们的实测：熵 `1.988 / ln(10) = 2.303`，几乎均匀 → 梯度没有方向 → 路由器学不到东西；
- 想让训练真正有用，把它压到 `0.5` 以下（做法见 [Roadmap v0.4](../README.md#-roadmap)）。

仓库当前的生成方式：

```
概率 = softmax( (0.35 · minmax(BGE余弦) + 0.65 · minmax(LLM 0-10 分)) / 0.5 )
```

`0.35 / 0.65 / 0.5` 对应 `W_BGE / W_LLM / SOFTMAX_T`，写在 `auto_data_agent.py` 顶部。

---

## 3. meta.json 字段表

真实样例（截取，字段名逐字对应）：

```json
{
  "created_at": "2026-11-29 15:40:12",
  "shapes": {
    "query_vecs": [704, 1024],
    "memory_vecs": [704, 10, 1024],
    "teacher_probs": [704, 10]
  },
  "embed_dim": 1024,
  "fusion": {
    "w_bge": 0.35,
    "w_llm": 0.65,
    "temperature": 0.5,
    "llm_model": "qwen3:14b",
    "bge": "bge-m3:latest"
  },
  "sources": { "local": 204, "cloud": 500 },
  "quality": {
    "llm_valid_pairs": 7040,
    "llm_total_pairs": 7040,
    "degraded_queries": 0,
    "gold_hit_rate": 0.175
  },
  "queries": [
    "我有个游戏点子，先帮我出一份完整策划案…"
  ],
  "candidates": [
    [
      { "text": "我先看这两份文件的实际结构和内容…", "bge_cos": 0.6132, "llm": 10.0, "prob": 0.2733 },
      { "text": "播放器按秒级切片同步高亮…",       "bge_cos": 0.4011, "llm": 0.0,  "prob": 0.0312 }
    ]
  ],
  "elapsed_sec": 793.9
}
```

| 字段 | 必需 | 说明 |
|---|---|---|
| `queries` | ✅ | `List[str]`，长度 N，顺序必须与三个 `.pt` 的第 0 维一致 |
| `candidates` | ✅ | `List[List[{text, bge_cos, llm, prob}]]`，`candidates[i]` 长度 = K |
| `candidates[i][j].text` | ✅ | 记忆原文，**唯一**的语义来源（面板显示、库去重都靠它） |
| `candidates[i][j].prob` | ➖ | 与 `teacher_probs[i][j]` 相同的冗余副本，便于肉眼核对 |
| `shapes` | ➖ | 只用于自检，代码会实际读张量形状 |
| `embed_dim` | ➖ | 同上 |
| `fusion` | ➖ | 记录了标签是怎么融合的，复现实验时需要 |
| `quality` | ➖ | 打标成功率、降级 query 数、gold 命中率 |
| `sources` | ➖ | 本地 / 云端各贡献了多少条 |

**最小可运行 meta.json 只需要 `queries` + `candidates[][].text`**，其余全是可选元信息。

---

## 4. 六条不变量（踩过坑才写的）

这六条只要破一条，程序不一定会报错，但结果会静默错掉——最难查。

### ① `teacher_probs` 每行必须和为 1

`KLDivLoss` 不会检查 target 是否归一化。和 < 1 时训练目标本身就是错的，loss 看着在降，模型学的是错误分布。

`real_dataset.py` 里做了**落库重归一化**：原始 10 个候选只有一部分进记忆库，剩下的概率质量要按比例摊回去。

### ② `memory_vecs[i][j]` 必须与 `candidates[i][j]["text"]` 对齐

**这条我们真栽过。** 早期实现里存"记忆首次出现的 query_id"，取值时写成 `mem_vecs[qid, 0]`——
永远读第 0 个候选，而该记忆可能出现在第 3 个位置。后果是**整个记忆库的文本和向量错位**：
面板上显示"热水泡脚"，实际打分用的是"癌细胞转移"的向量。检索结果驴唇不对马嘴，看起来像"模型幻觉"，
实际是索引 bug。修完后自检：

```
记忆库 240 条 | 自匹配 top1 1.000 | bank 向量 vs 该文本所有出现位置 的最小余弦 = 1.00000
```

**自检方法**：拿记忆库每条向量当 query 去检索它自己，top-1 命中率应该接近 1.0。低于 0.95 就说明错位了。

### ③ `D` 在 `query_vecs` 和 `memory_vecs` 之间必须一致

双塔输入维度是同一个。混用 `bge-small-zh`（512）和 `bge-m3`（1024）会在第一层 `Linear` 直接崩。

### ④ `K` 必须固定

`[N, K, D]` 是稠密张量。变长候选请补齐，不要存成 list of tensor。

### ⑤ 文本不能为空、不要带角色前缀

`"User: xxx"` / `"Assistant: xxx"` 这种前缀会被编码进向量，污染相似度。清洗时先剥掉。

### ⑥ 同一段文本尽量只保留一条

去重键我们用的是"去掉空白后的前 100 字"。重复记忆会挤占库容，也会让 top-k 命中率虚高。

---

## 5. 用 auto_data_agent.py 生成数据

脚本位置：`C:\Users\OS\Desktop\chat_logs\auto_data_agent.py`（不在本仓库内，它属于数据侧工具）。
**它全程只读**：不修改、不移动、不删除任何原始文件；SQLite 用 `mode=ro&immutable=1` 打开。

### 5.1 它做五件事

```
① 本地挖矿   扫 WorkBuddy / 豆包 目录，解析 .md / .json / .jsonl / .db
② 云端拉取   datasets + hf-mirror 拉 COIG-CQIA 500 条中文 QA
③ 智能切分   清洗 → 30-100 字记忆片段 + 对应 Query
④ Ollama 打标 本地大模型给 (Query, 候选记忆) 打 0-10 分（4 次重试 + 断点缓存）
⑤ 融合落盘   BGE 余弦 × Ollama 分 → teacher 软标签 → 三个 .pt + meta.json
```

### 5.2 前置依赖

```bash
pip install torch numpy aiohttp requests datasets
# 需要一个本地 Ollama（打标用），模型建议 7B 以上
ollama serve
ollama pull qwen3:14b        # 或 qwen:7b / writer14b
ollama pull bge-m3           # 嵌入用
```

没有 Ollama 也能跑：加 `--no-llm`，teacher 退化成纯 BGE 余弦（能用，但标签更软）。

### 5.3 四步走（按顺序，别跳）

```bash
cd C:\Users\OS\Desktop\chat_logs

# ① 先看能挖到什么（安全，不写盘、不调模型）
python auto_data_agent.py --dry-run

# ② 只挖矿，落 corpus.jsonl，人工抽查质量
python auto_data_agent.py --mine-only

# ③ 小样本冒烟：3 条 query 打通 Ollama 打标链路
python auto_data_agent.py --skip-cloud --max-queries 3 --out-dir ./_smoke

# ④ 正式全量（我们实测：704 query × 10 候选，打标 7040/7040 全部有效，耗时 794 秒）
python auto_data_agent.py
```

### 5.4 参数表

| 参数 | 默认 | 说明 |
|---|---|---|
| `--dry-run` | off | 只扫描打印清单 |
| `--mine-only` | off | 只挖矿，不打标 |
| `--skip-cloud` | off | 不拉 COIG-CQIA |
| `--limit-cloud` | 500 | 云端拉多少条 |
| `--max-queries` | 0（全部） | 本次最多处理多少 query |
| `--candidates` | 10 | 每条 query 取几个候选记忆（= K） |
| `--no-llm` | off | 跳过 Ollama，纯 BGE 标签 |
| `--concurrency` | 3 | Ollama 并发数 |
| `--embed-backend` | auto | `auto` / `ollama` / `st` |
| `--base-dir` | `~/Desktop/chat_logs` | 挖矿落盘根目录 |
| `--out-dir` | `<base-dir>/router_dataset` | 三个 .pt 的输出目录 |
| `--extra-dir` | 空 | **额外要扫的目录**（接自己数据的关键） |
| `--seed` | 42 | 随机种子 |

### 5.5 产出验收

```bash
python -c "
import json, torch
qv = torch.load('router_dataset/all_query_vecs.pt')
mv = torch.load('router_dataset/all_memory_vecs.pt')
tp = torch.load('router_dataset/all_teacher_probs.pt')
m  = json.load(open('router_dataset/meta.json', encoding='utf-8'))
print('query   ', tuple(qv.shape))
print('memory  ', tuple(mv.shape))
print('teacher ', tuple(tp.shape), '行和', float(tp[0].sum()))
print('queries ', len(m['queries']), '| 候选条目', sum(len(c) for c in m['candidates']))
print('质量    ', m['quality'])
"
```

期望：三个形状的第 0 维相同，`行和 == 1.0`，`queries` 条数与形状一致。

### 5.6 我们踩过的两个坑（已修，但你要知道）

1. **打分全是 0**：提示词里给 `{"scores": [0,0,...]}` 做格式示例，小模型会原样复读。
   改成「输出逗号分隔整数」后正常，并加了「全同分自动重试」。
2. **Query 全是系统噪声**：WorkBuddy 的 user 消息被 `<system-reminder>` 包着，assistant 文本块 `type` 是
   `output_text`（不是 `text`）。不先剥 wrapper 就抽，会得到一堆 `TaskOutput tool`、`tool_use_id`。

---

## 6. 接你自己的数据：三条路

### 路线 A：你也有 WorkBuddy / Claude Code 会话（最省事）

```bash
python auto_data_agent.py --extra-dir "D:\my_chats" --skip-cloud
```

`--extra-dir` 会追加扫描目录，同样只读。支持 `.md` / `.json` / `.jsonl` / `.db`。

### 路线 B：从零手搓一个最小数据集（30 行，验证管线用）

不接任何真实数据，纯造数据验证「格式对不对、代码跑不跑得通」。存成 `make_demo_data.py` 直接跑：

```python
import json, random
from pathlib import Path
import torch

N, K, D, T = 80, 6, 128, 6          # T = 主题数
out = Path("router_dataset"); out.mkdir(exist_ok=True)
random.seed(0); torch.manual_seed(0)

# 每个主题一个基向量，同主题的句子向量 = 基向量 + 噪声
basis = torch.nn.functional.normalize(torch.randn(T, D), dim=-1)
def vec(topic, noise=0.55):
    v = basis[topic] + noise * torch.randn(D)
    return torch.nn.functional.normalize(v, dim=-1)

queries, cands, qv, mv, tp = [], [], [], [], []
for i in range(N):
    t = i % T
    q_text = f"主题{t} 的问题：这个领域里第 {i} 个具体疑问怎么处理？"
    qvec = vec(t, 0.45)
    c_texts, c_vecs, weights = [], [], []
    for j in range(K):
        same = (j < 2)                                  # 前 2 个是同主题正例
        ct = t if same else (t + 1 + j) % T
        c_texts.append(f"主题{ct} 的记忆片段 #{i}-{j}：关于该领域的具体经验描述。")
        c_vecs.append(vec(ct))
        weights.append(1.0 if same else 0.05)
    w = torch.tensor(weights); w = w / w.sum()
    queries.append(q_text); cands.append([{"text": x, "prob": round(float(p), 6)}
                                          for x, p in zip(c_texts, w)])
    qv.append(qvec); mv.append(torch.stack(c_vecs)); tp.append(w)

torch.save(torch.stack(qv), out / "all_query_vecs.pt")
torch.save(torch.stack(mv), out / "all_memory_vecs.pt")
torch.save(torch.stack(tp), out / "all_teacher_probs.pt")
(out / "meta.json").write_text(json.dumps({
    "shapes": {"query_vecs": [N, D], "memory_vecs": [N, K, D], "teacher_probs": [N, K]},
    "embed_dim": D,
    "queries": queries,
    "candidates": cands,
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"已生成 {N} query × {K} 候选, D={D} -> {out.resolve()}")
```

然后直接跑：

```bash
python make_demo_data.py
python app.py                      # 读 ./router_dataset
python tran_router_v4.py --epochs 300
```

### 路线 C：你已经有 embedding，只缺 teacher 标签

三个张量自己拼，teacher 用「同主题=1、其他=0」或者「BGE 余弦 top-2 = 1」这类硬标签先跑通：

```python
# 硬标签：余弦 top-2 记 1，其余 0
sim = torch.nn.functional.normalize(qv, dim=-1) @ torch.nn.functional.normalize(mv, dim=-1).transpose(1, 2)
top2 = sim.topk(2, dim=-1).indices
tp = torch.zeros_like(sim).scatter_(-1, top2, 1.0)
tp = tp / tp.sum(-1, keepdim=True)
```

**硬标签的熵远低于软标签**，是我们 Roadmap 里最看好的一条改进方向。

---

## 7. 自检脚本

把这段存成 `check_dataset.py`，每次生成完数据跑一遍：

```python
import json, sys
from pathlib import Path
import torch

d = Path(sys.argv[1] if len(sys.argv) > 1 else "router_dataset")
qv = torch.load(d / "all_query_vecs.pt", map_location="cpu")
mv = torch.load(d / "all_memory_vecs.pt", map_location="cpu")
tp = torch.load(d / "all_teacher_probs.pt", map_location="cpu")
meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))

errs, warns = [], []
N, D = qv.shape
N2, K, D2 = mv.shape
N3, K3 = tp.shape

if not (N == N2 == N3):            errs.append(f"N 不一致: query {N} / memory {N2} / teacher {N3}")
if D != D2:                        errs.append(f"D 不一致: query {D} / memory {D2}")
if K != K3:                        errs.append(f"K 不一致: memory {K} / teacher {K3}")
if len(meta["queries"]) != N:      errs.append(f"meta.queries 长度 {len(meta['queries'])} != {N}")
if len(meta["candidates"]) != N:   errs.append(f"meta.candidates 长度 {len(meta['candidates'])} != {N}")

row_sum = tp.sum(-1)
if not torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-4):
    errs.append(f"teacher 行和不为 1: min {row_sum.min():.4f} max {row_sum.max():.4f}")
if (tp < 0).any():                 errs.append("teacher 存在负值")
if torch.isnan(qv).any() or torch.isnan(mv).any(): errs.append("向量里有 NaN")

for i, row in enumerate(meta["candidates"]):
    if len(row) != K:              errs.append(f"第 {i} 行候选数 {len(row)} != K={K}"); break
    if any(not str(c.get("text", "")).strip() for c in row):
        errs.append(f"第 {i} 行有空文本"); break

# 熵：越接近 ln(K) 说明标签越软（越难学）
ent = float(-(tp.clamp_min(1e-9).log() * tp).sum(-1).mean())
import math
print(f"形状 OK: query {tuple(qv.shape)} memory {tuple(mv.shape)} teacher {tuple(tp.shape)}")
print(f"teacher 熵 {ent:.3f} / ln(K)={math.log(K):.3f}  ->  {'偏软，建议锐化' if ent > 0.7 * math.log(K) else 'ok'}")
print(f"每条 query 平均非零标签 {(tp > 0).sum(-1).float().mean():.1f} 个")

if errs:
    print("\n❌ 校验失败:"); [print("  -", e) for e in errs]; sys.exit(1)
print("\n✅ 全部通过")
```

---

## 8. 常见报错对照表

| 报错 | 原因 | 修法 |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied (1x512 and 1024x512)` | query 和 memory 用了不同嵌入模型 | 统一 `D`，重跑编码 |
| `KLDivLoss: 结果为 nan` | teacher 行和 ≠ 1，或含负值 | 除以 `sum(-1, keepdim=True)`，`clamp(min=0)` |
| `stack expects each tensor to be equal size` | `K` 不固定 | 补齐到最大 K |
| `找不到 all_query_vecs.pt` | `ROUTER_DATA_DIR` 指错了 | `--dry-run` 看路径，或设环境变量 |
| 检索结果与文本对不上 | **`memory_vecs` 与 `candidates[].text` 错位** | 用第 4 节的自检方法验证自匹配率 |
| 面板一片空白、概率全 0.00% | 记忆库太小 + `T_ret` 太高 | 加 `--library 240`，或降 `T_ret` |
| 训练 loss 不降 | `weight_decay` 过大（`1e-2` 会把模型正则死） | 用 `1e-4` |

---

<div align="center">

**数据格式对了，剩下的事才值得讨论。**
<sub>如果这份文档帮你省掉一次三小时的排查，那就是它存在的意义。</sub>

</div>

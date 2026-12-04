<div align="center">

# Local-RAG-Reranker

### 告别死板 RAG —— 带防幻觉与旧方案淘汰的轻量级重排器

### *A dead-simple local reranker with refusal gating and stale-memory eviction*

[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![self-test](https://github.com/wobushixxk/tran-transformer/actions/workflows/ci.yml/badge.svg)](https://github.com/wobushixxk/tran-transformer/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training](https://img.shields.io/badge/Training-not%20required-brightgreen)]()
[![Files](https://img.shields.io/badge/Core-1%20file-blue)]()

*一个文件，一张 JSON，一个冻结的编码器。不训练，不起服务，不装向量数据库。*

</div>

---

## 为什么要写这东西 / Why

**EN** — Two things break real-world RAG, and neither is fixed by a bigger model.

**中文** — 真实场景里 RAG 翻车的地方基本就两个，而且都不是换个更大的模型能解决的。

### 痛点一：库里没有，它也要硬凑 / It hallucinates when the answer isn't there

传统 RAG 的流程是「取 top-k → 塞进 prompt」。它**永远不会返回空**。于是你问一个库里根本没有的东西，它会挑三条最不像错的塞给你，然后模型一本正经地开始编。

经典场面：问「为什么宋太祖要杯酒释兵权」，检索器从一堆技术笔记里捞出「热水泡脚可以改善局部血液循环」——因为它们在向量空间里离得不远，而 top-k 这个动作不允许它说「我不知道」。

**这个项目里，检索器可以返回空列表。**

In classic RAG the retriever can never say *nothing*. Ask about something outside the corpus and it hands you the three least-wrong passages, and the model confidently builds an answer on top of them. Here, `search()` is allowed to return `[]` — and that's a feature, not an error.

### 痛点二：分不清过时的旧代码和现在的新方案 / It can't tell stale code from current code

这条更隐蔽。你的库里同时躺着：

```
Playwright 报 SSL 错误时，使用旧版参数 ignoreHTTPSErrors=True（已废弃写法）
Playwright 报 SSL 错误时，在 browser.new_context(ignore_https_errors=True) 中忽略证书
```

**两句话意思几乎一样，余弦相似度几乎一样。** 纯向量检索会把它们并列返回，然后模型有一半概率照着那条已经废弃的写法给你改代码。语义相似度衡量的是「像不像」，不是「对不对、是不是最新的」。

This one is nastier: two memories can be semantically near-identical while one is **obsolete**. Cosine similarity measures *similarity*, not *currency*. A frozen vector store has no way to know the first one was deprecated last month.

---

## 怎么解决的 / How

四个特性，都不需要训练。

| | 特性 | 做了什么 | 位置 |
|---|---|---|---|
| 🧱 | **冻结 BGE 底座** | `BAAI/bge-small-zh-v1.5` 编码，512 维，不微调。冷启动即用，表征空间不会被几百条小数据带偏 | `_encode()` |
| 🚪 | **拒答门控** | 库内最高余弦 < `reject_threshold`（默认 `0.45`）→ 直接返回 `[]` | `search()` |
| ⚖️ | **效用重排 + 衰减** | 反馈改效用，效用调制排序；未被命中的记忆每轮向 0 收敛 | `feedback()` / `decay()` |
| 💾 | **JSON 持久化** | 文本 + 向量 + 效用 + 时间戳，写临时文件后原子替换，重启不丢状态 | `save()` / `load()` |

### 排序公式：为什么效用是「乘法」不是「加法」

大多数做法是 `score = cos + α·utility`。**这个写法有个坑，我实测撞到了。**

给一条毫不相关的记忆（`cos = 0.43`）刷满分 `utility = +2.0`，按加法它拿到 `0.43 + 0.4 = 0.83`，**反超了 `cos = 0.81` 的正确记忆**。等于说只要点几次赞，垃圾就能压过正确答案。

所以这里用的是乘性调制：

```python
score = cos × (1 + α × normalize(utility))
# α = 0.15 → 效用只带来 [0.85, 1.15] 的幅度变化
```

效用再高也翻不过语义差距。同一个反例测下来：无关记忆刷满后得分 `0.4302 × 1.2 = 0.5162`，依然垫底。

> *Additive utility lets a high-score-but-irrelevant memory outrank a relevant one — I hit this in testing. Multiplicative modulation bounds utility to ±α of the cosine, so feedback can nudge the ranking but never invert it.*

### 旧方案淘汰：`supersedes`

```python
rk.add("新的写法……", memory_id="new_fix", supersedes="old_fix")
```

旧记忆会被直接压到效用下界（`-2.0`），排序时自然沉底，**但不删除**——留着做审计。实测 `old_fix` 的得分从 `0.8051` 掉到 `0.6441`，新方案 `0.8981` 稳居第一。

---

## 快速开始 / Quick Start

```bash
pip install -r requirements.txt

# 跑内置自测：拒答 / 新旧淘汰 / 刷分无效应 / 持久化 / 遗忘
python reranker.py
```

首次运行会下载 `BAAI/bge-small-zh-v1.5`（约 95MB，已内置 hf-mirror 镜像）。之后**只读本地缓存**，不会每次启动都去请求 Hub——那会让启动莫名卡十几秒，还会被限流。

GPU 会自动使用；几百到几千条记忆用 CPU 也完全够。

自测输出长这样：

```
[初始化] 设备=cuda | 阈值=0.45 | 效用调制=±20%
[测试 1 · 拒答门控] 库外问题返回 0 条（期望 0）
[测试 2 · 新旧方案排序]
  new_fix  cos=0.8981 util=+0.00 score=0.8981
  old_fix  cos=0.8051 util=-2.00 score=0.6441
[测试 3 · 刷分也无效应] 无关记忆刷满后的排序：['new_fix', 'old_fix', 'py_tip']
[ALL PASSED]
```

---

## 接入你的代码 / Usage

### 1. 建库

```python
from reranker import MemoryReranker

rk = MemoryReranker(
    store_path="memory_store.json",   # 状态文件，记得加进 .gitignore
    reject_threshold=0.45,            # 拒答阈值，按你的数据分布调
    utility_alpha=0.15,               # 效用影响幅度，0 = 完全忽略反馈
)

# 旧写法（假设早就躺在库里了）
rk.add("Playwright 报 SSL 错误时，用 ignoreHTTPSErrors=True（已废弃写法）。",
       memory_id="old_fix")

# 新方案上线，顺手淘汰它替代的旧方案（不删除，只压到效用下界）
rk.add("Playwright 报 SSL 错误时，在 browser.new_context(ignore_https_errors=True) 中忽略证书。",
       memory_id="new_fix", supersedes="old_fix")
```

### 2. 检索

```python
hits = rk.search("Playwright 报 SSL 证书错误怎么忽略？", top_k=3)

if not hits:
    # 空列表 = 库外问题，被门控拦下了
    print("库里没有相关内容，让模型直接说不知道，别硬答。")
else:
    for h in hits:
        print(h["id"], h["score"], h["text"])

# 偶尔想让它冒点别的（温度采样，不是 top-k）
surprises = rk.search("异步爬虫怎么做", top_k=3, explore=True, temperature=0.5)
```

返回结构：

```python
{"id": "new_fix", "text": "...", "cos": 0.8981, "utility": 0.0, "score": 0.8981}
```

### 3. 反馈

```python
rk.feedback("new_fix", reward=+1.0)   # 这条有用
rk.feedback("old_fix", reward=-1.0)   # 这条误导人，往下压
rk.decay()                            # 手动跑一轮遗忘（feedback 内部也会自动跑）
```

**沉睡记忆的唤醒**：一条被压到 `utility < -0.5` 的记忆，如果某天吃到正反馈，会按 `0.2×旧值 + 3×奖励` 重算——一次偶然的命中把它重新拉回来。反过来，千万别写成 `utility * 3`，那对负值是二次惩罚，越唤醒睡得越死。

### 4. 观测与维护

```python
rk.stats()            # {count, dim, device, utility_mean, deprecated, ...}
rk.deprecate("xxx")   # 手动标记过时
rk.remove("xxx")      # 物理删除
```

---

## 参数怎么调 / Tuning

| 参数 | 默认 | 什么时候改 |
|---|---|---|
| `reject_threshold` | `0.45` | **最该调的一个**。该拒答却返回了，往上调 0.02；该答却被拒了，往下调。用你自己的问答对扫一遍最准 |
| `utility_alpha` | `0.15` | 反馈噪声大就调小，想让它更「记仇」就调大（别超 0.3，否则反馈开始主导排序） |
| `decay_rate` | `0.02` | 每次反馈时其他记忆衰减多少。库更新快就调大 |
| `utility_bounds` | `(-2, 2)` | 防刷分。上下界就是调制幅度的端点 |
| `local_files_only` | `True` | 首次使用需设 `False` 走一次下载 |

---

## 诚实的局限 / Limitations

- **`reject_threshold` 是全局常量，不区分查询长度和领域。** 短 query、冷门术语容易被误拒；同领域长文本又容易被误收。生产环境建议按领域分别配阈值。
- **拒答门控会连 `explore=True` 一起拦住。** 门控在采样之前，所以「库外问题」即使开了高温发散也只会得到空列表——发散被限制在库内。想要「跳出库外联想」，得把门控放到采样之后，但那样幻觉又回来了。这是设计上的取舍，不是 bug。
- **同义但无关的记忆仍会互相挤占。** 语义相似度就是这个水平，指望它区分「SSL 报错」和「SSL 证书过期」这种细粒度差别不现实。
- **`supersedes` 需要你自己判断谁替代了谁**，不会自动发现新旧关系。库大了这是体力活。
- **效用是单机内存态。** 多进程同时写同一个 JSON 会互相覆盖，没有加锁。
- **只在中文语料上调过阈值**，英文请自己重扫一遍。
- **不做分块、不做文档解析。** 输入就是字符串，切分是上游该干的事。

---

## 它不适合什么 / When not to use this

- 库超过几十万条 → 该上向量数据库，别用 `torch` 全量矩阵乘
- 需要多租户、权限隔离 → 该上正经服务
- 需要跨语言检索 → 换多语言编码器，阈值重扫
- 想要「自动学会什么该被检索」→ 那需要训练，这个项目刻意不训练

---

## 📄 License

[MIT](LICENSE) —— 随便用，出问题别找我。

<div align="center">

**如果它帮你挡掉了一次幻觉，就算没白写。**
**If this saved you from one hallucinated answer, it did its job.**

</div>

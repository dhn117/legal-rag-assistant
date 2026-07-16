# 法律领域多轮 RAG 智能问答系统

本项目是一个面向法律法规知识库的 **法律领域多轮 RAG 智能问答系统**。系统基于本地模型和本地检索服务构建，支持法律法规检索、证据引用、结构化回答、多轮追问、拒答控制和自动化评测。

系统输出仅用于法律信息参考，不构成正式法律意见。

---

## 核心能力

- 法律法规数据清洗、分区与法条级切分
- BGE-M3 向量化
- Elasticsearch BM25 + dense vector 混合检索
- RRF 融合排序
- BGE-Reranker 精排
- 本地 Qwen2.5-7B-Instruct 生成回答
- 基于证据编号 `[C1]`、`[C2]` 的引用输出
- 非法律问题、地方性法规、历史版本查询的安全拒答
- 答案安全检查、引用校验、答案润色与结构化
- FastAPI `/search`、`/answer`、多轮 /chat 接口
- conversation_id 会话管理与 standalone_query 追问改写
- 固定评测集、API 回归评测和最终验收脚本

---

## 技术栈

| 模块 | 技术 |
|---|---|
| API 服务 | FastAPI / Uvicorn |
| 检索引擎 | Elasticsearch |
| 稀疏检索 | BM25 |
| 向量检索 | dense_vector / HNSW |
| 中文分析器 | SmartCN |
| Embedding | BGE-M3 |
| Reranker | BGE-Reranker-v2-m3 |
| 生成模型 | 本地 Qwen2.5-7B-Instruct |
| RAG 组件 | LangChain / LangChain HuggingFace |
| 多轮记忆 | SQLite |

---

## 项目结构

```text
legal-rag-assistant/
├── README.md
├── .env.example
├── .gitignore
├── config/
├── data/
│   └── evaluation/
├── scripts/
├── src/
│   └── legal_rag/
│       ├── api/
│       ├── answering/
│       ├── context/
│       ├── conversation/
│       ├── embeddings/
│       ├── evaluation/
│       ├── generation/
│       ├── query/
│       ├── reranking/
│       └── search/
└── tests/
```

---

## 数据来源与声明

本项目使用的法律法规原始数据来源于开源项目：

```text
https://github.com/twang2218/law-datasets/tree/main/law-and-regulations
```

原始数据集由上述项目整理并发布。本项目在此基础上进行数据清洗、字段规范化、法规状态识别、数据分区、法条级切分、向量化、混合检索、重排序和问答系统构建。

本仓库默认不提交原始数据文件、处理后的中间数据、向量文件或 Elasticsearch 索引数据。需要复现实验或重新构建索引时，请自行从原数据集仓库获取数据，并遵守原仓库的许可证、版权声明和使用限制。

本项目重点在于法律领域 RAG 系统工程实现，不主张对原始法律法规数据集拥有所有权。

---

## 数据分区设计

法律法规数据处理后划分为：

| 分区 | 说明 |
|---|---|
| `current_core` | 当前有效的中央核心法律法规，默认在线问答使用 |
| `current_supplemental` | 当前有效的补充性法律材料 |
| `local_current` | 当前有效地方性法规，当前默认拒答，后续将持续完善这一部分 |
| `history` | 已修改、废止或历史版本法规，当前默认拒答，后续将持续完善这一部分 |
| `quarantine` | 状态异常或元数据不明确文件，不进入默认问答 |

当前 API 默认查询：

```text
partition = current_core
statuses = ["effective"]
```

---

## RAG 流程

单轮 `/answer` 流程：

```text
用户问题
→ 查询规范化
→ 法律意图路由
→ BM25 检索
→ dense vector 检索
→ RRF 融合
→ BGE-Reranker 精排
→ Context Pack 构造
→ Qwen2.5 生成
→ 引用校验
→ 安全检查
→ 答案润色
→ 答案结构化
→ 返回结果
```

多轮 `/chat` 流程：

```text
用户问题 + conversation_id
→ 读取最近历史
→ 判断是否追问
→ 改写 standalone_query
→ 每轮重新检索法律证据
→ 生成结构化答案
→ 保存本轮 turn
```

多轮历史只用于理解追问，不替代法律证据检索。

---

## 环境准备

激活环境：

```bash
conda activate /mnt/disk1/dhn/env/legal-rag
cd /mnt/disk1/dhn/legal-rag-assistant
```

安装依赖：

```bash
pip install -e ".[dev,search,api]"
```

复制配置模板：

```bash
cp .env.example .env
```

根据本地模型路径、GPU 编号和 Elasticsearch 地址修改 `.env`。

---

## 本地模型路径

默认模型路径：

```text
Embedding:
  /mnt/disk1/dhn/models/bge-m3

Reranker:
  /mnt/disk1/dhn/models/bge-reranker-v2-m3

Generator:
  /mnt/disk1/dhn/models/Qwen2.5-7B-Instruct
```

本项目不使用 OpenAI API、DeepSeek API、vLLM、Ollama 或其他远程大模型服务。

---

## 启动服务

启动 Elasticsearch：

```bash
docker compose up -d elasticsearch
```

启动 FastAPI：

```bash
mkdir -p logs run

CUDA_VISIBLE_DEVICES=2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TOKENIZERS_PARALLELISM=false \
python -m uvicorn \
  legal_rag.api.app:app \
  --host 127.0.0.1 \
  --port 8000 \
  --workers 1 \
  > logs/api.log 2>&1 &

echo $! > run/api.pid
```

检查服务：

```bash
curl -sS http://127.0.0.1:8000/ready | python -m json.tool
```

---

## API 使用

### 检索证据 `/search`

```bash
curl -sS \
  -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "劳动合同试用期最长多久",
    "partition": "current_core",
    "statuses": ["effective"]
  }' \
  | python -m json.tool
```

### 单轮问答 `/answer`

```bash
curl -sS \
  -X POST http://127.0.0.1:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "劳动合同试用期最长多久",
    "partition": "current_core",
    "statuses": ["effective"]
  }' \
  | python -m json.tool
```

### 多轮问答 `/chat`

第一轮：

```bash
curl -sS \
  -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "劳动合同试用期最长多久",
    "partition": "current_core",
    "statuses": ["effective"]
  }' \
  | tee /tmp/chat_turn1.json \
  | python -m json.tool
```

第二轮追问：

```bash
CONV_ID=$(python - <<'PY'
import json
from pathlib import Path
payload = json.loads(Path("/tmp/chat_turn1.json").read_text(encoding="utf-8"))
print(payload["conversation_id"])
PY
)

curl -sS \
  -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d "{
    \"conversation_id\": \"${CONV_ID}\",
    \"query\": \"那不满三个月呢？\",
    \"partition\": \"current_core\",
    \"statuses\": [\"effective\"]
  }" \
  | python -m json.tool
```

---

## 答案格式

系统答案通常包含：

```text
结论：
具体说明：
法律依据：
适用说明：
提示：以上仅为法律信息参考，不构成正式法律意见。
```

引用编号来自检索证据，例如：

```text
[C1] 《中华人民共和国劳动合同法》第十九条
```

---

## 项目边界

当前支持：

```text
中央核心法律法规
现行有效法律问答
单轮 RAG
多轮 RAG
引用校验
结构化回答
自动评测
API 服务
```

当前暂不支持：

```text
地方性法规在线问答
历史版本法规时间线问答
外部互联网实时检索
用户登录鉴权
Web 前端
自主 Agent 工具调用
```

后续将持续优化项目。

---

## 免责声明

本系统输出仅为法律信息参考，不构成正式法律意见。实际案件或争议处理应结合具体事实、证据材料、适用地域、时效要求，并咨询专业法律人士。

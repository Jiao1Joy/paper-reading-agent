# 学术论文智能研读 Agent

**面向科研人员的 AI Agent 项目** —— 以「上传论文 → 自动解析 → 交互问答 → 知识沉淀」为核心闭环，用 AI 解决论文阅读效率问题。

## 核心功能

| 功能 | 说明 |
|------|------|
| 📄 **论文导入与解析** | 支持 PDF 上传和 arXiv 链接获取，自动提取标题、作者、摘要、章节结构 |
| 💬 **深度交互问答** | 基于 RAG 的论文问答，Agent 自主检索 + 联网搜索，回答带引用定位 |
| 📝 **多粒度摘要生成** | 三种粒度：一句话梗概 / 段落精炼 / 结构化长摘要（背景→方法→结果→局限） |
| 🔍 **跨论文对比分析** | 两篇论文五维对比：研究问题、方法路线、实验设置、核心贡献、局限性 |
| 📚 **个人知识库管理** | 论文笔记持久化存储，支持检索、删除管理 |

## Agent 架构

```
用户输入 → Planner（任务拆解） → Executor（工具调用） → Reflector（反思校验） → 输出回答
                │                      │
                ▼                      ▼
          短期记忆缓冲            ┌─────────────┬─────────────┐
          （对话上下文）          │  RAG 引擎    │  网络搜索    │  论文元数据
                                │ (ChromaDB)  │ (DuckDuckGo) │  (SQLite)
                                └─────────────┴─────────────┘
```

- **Agent 模式**：ReAct 循环（Plan → Execute → Reflect），LLM 自主决定何时调用工具、何时给出最终回答
- **Memory**：短期记忆（对话缓冲）+ 长期记忆（SQLite 知识库）
- **RAG**：ChromaDB 向量检索 + Ollama `nomic-embed-text` 本地 Embedding

## 技术栈

| 层级 | 技术 |
|------|------|
| LLM | DeepSeek API（OpenAI 兼容，可替换） |
| Agent 框架 | 自实现 ReAct 循环 |
| Embedding | Ollama + nomic-embed-text（本地，免费） |
| 向量数据库 | ChromaDB |
| 知识库 | SQLite + SQLAlchemy ORM |
| PDF 解析 | PyMuPDF |
| 前端 | Gradio 6.x |
| 搜索 | DuckDuckGo（免费，无需 API Key） |

## 快速启动

### 前置条件

- Python 3.10+
- [Ollama](https://ollama.com) 已安装并拉取 embedding 模型：
  ```bash
  ollama pull nomic-embed-text
  ollama serve
  ```
- DeepSeek API Key（[获取地址](https://platform.deepseek.com)）

### 安装与运行

```bash
cd idea
pip install -r requirements.txt
set DEEPSEEK_API_KEY=sk-your-real-key
python main.py
```

浏览器打开 `http://localhost:7860`

### 使用流程

1. **导入论文**：在「论文导入」页上传 PDF 或粘贴 arXiv 链接 → 解析 → 加入知识库
2. **问答**：在「论文问答」页下拉选择论文，自由提问
3. **摘要**：在「摘要生成」页选择粒度和论文，一键生成
4. **对比**：在「论文对比」页选择两篇论文，自动对比分析
5. **管理**：在「知识库管理」页查看和删除已入库论文

## 项目结构

```
idea/
├── main.py            # Gradio 前端（5 个功能标签页）
├── agent.py           # ReAct Agent 循环
├── rag.py             # RAG 引擎（分块、向量嵌入、检索）
├── memory.py          # 短期记忆 + SQLite 长期记忆
├── tools.py           # 工具集（PDF 解析、arXiv 获取、网络搜索）
├── llm.py             # LLM 客户端（OpenAI 兼容）
├── config.py          # 全局配置
├── requirements.txt   # 依赖清单
└── data/              # 运行时数据（自动生成）
```

## 配置说明

通过环境变量配置：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `DEEPSEEK_API_KEY` | LLM API Key | - |
| `LLM_BASE_URL` | LLM API 地址 | `https://api.deepseek.com` |
| `LLM_MODEL` | LLM 模型名 | `deepseek-chat` |
| `EMBEDDING_BASE_URL` | Embedding 服务地址 | `http://localhost:11434/v1` |
| `EMBEDDING_MODEL` | Embedding 模型名 | `nomic-embed-text` |

## License

MIT

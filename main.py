"""
Gradio UI — Academic Paper Reading AI Agent.
Run:  python main.py
"""

import gradio as gr
from agent import agent
from memory import long_term
from rag import rag
from tools import parse_pdf, fetch_arxiv
from llm import llm


# ── Helpers ────────────────────────────────────────

def _parse_paper_id(selection):
    """'42: Title...' → 42"""
    if not selection:
        return None
    try:
        return int(selection.split(":")[0])
    except ValueError:
        return None


def _refresh_paper_choices():
    papers = long_term.get_all_papers()
    if not papers:
        return []
    return [f"{p['id']}: {p['title'][:60]}" for p in papers]


# ── Tab 1: Import ──────────────────────────────────

def handle_pdf(file):
    if file is None:
        return "", "", "", "请先上传 PDF 文件", ""
    r = parse_pdf(file.name)
    meta = (
        f"**标题**: {r['title']}\n\n"
        f"**作者**: {r['authors']}\n\n"
        f"**摘要**: {r['abstract'][:500]}"
    )
    sections = "\n".join(
        f"- **{h}** ({len(c)} chars)" for h, c in r["sections"].items()
    )
    info = meta + f"\n\n**检测到的章节**:\n{sections}" if sections else meta
    return info, r["full_text"], r["title"], r["authors"], r["abstract"]


def handle_arxiv(url):
    if not url.strip():
        return "", "", "", "", "请输入 arXiv 链接或 ID", ""
    r = fetch_arxiv(url)
    if r is None:
        return "", "", "", "", "获取失败，请检查链接或 ID", ""
    meta = (
        f"**标题**: {r['title']}\n\n"
        f"**作者**: {r['authors']}\n\n"
        f"**摘要**: {r['abstract'][:500]}"
    )
    return meta, r["full_text"], r["title"], r["authors"], r["abstract"]


def handle_add_to_kb(full_text, title, authors, abstract, source):
    if not full_text:
        return "⚠️ 没有论文数据可添加"
    pid = long_term.add_paper(
        title=title or "Unknown",
        authors=authors or "Unknown",
        abstract=abstract or "",
        sections={},
        full_text=full_text,
        source=source,
    )
    n_chunks = rag.index_paper(pid, full_text)
    long_term.update_paper(pid, chunk_count=n_chunks)
    long_term.add_note(pid, f"Paper imported from {source}", "system")
    return f"✅ 已添加到知识库！ID={pid}，切片数={n_chunks}"


# ── Tab 2: Q&A ─────────────────────────────────────

def handle_chat(message, history, paper_selection):
    """Return (cleared_input, updated_history)."""
    pid = _parse_paper_id(paper_selection)
    if not pid:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "请先在左侧下拉框中选择一篇论文。"})
        return "", history
    history.append({"role": "user", "content": message})
    response = agent.run(message, paper_id=pid)
    history.append({"role": "assistant", "content": response})
    return "", history


# ── Tab 3: Summary ─────────────────────────────────

def handle_summary(paper_selection, granularity):
    pid = _parse_paper_id(paper_selection)
    if not pid:
        return "请先选择一篇论文"

    paper = long_term.get_paper(pid)
    if not paper:
        return "论文不存在"

    prompts = {
        "一句话梗概": "用一句话（不超过50字）概括这篇论文的核心贡献。",
        "段落级精炼": "用约200字总结这篇论文的研究问题、方法和主要发现。",
        "结构化长摘要": "按以下结构生成详细总结：\n1. 研究背景与动机\n2. 核心问题\n3. 方法/模型\n4. 实验与结果\n5. 贡献与局限",
    }

    chunks = rag.search(pid, "main contribution method results findings", top_k=8)
    context = "\n\n".join(c["text"] for c in chunks)

    prompt = (
        f"论文：{paper.title}\n作者：{paper.authors}\n摘要：{paper.abstract}\n\n"
        f"全文片段：\n{context[:4000]}\n\n"
        f"任务：{prompts[granularity]}"
    )
    summary = llm.chat([{"role": "user", "content": prompt}], max_tokens=1024)
    long_term.add_note(pid, summary, f"summary_{granularity}")
    return summary


# ── Tab 4: Comparison ──────────────────────────────

def handle_compare(sel_a, sel_b):
    id_a = _parse_paper_id(sel_a)
    id_b = _parse_paper_id(sel_b)
    if not id_a or not id_b:
        return "请选择两篇论文"

    pa = long_term.get_paper(id_a)
    pb = long_term.get_paper(id_b)
    if not pa or not pb:
        return "论文不存在"

    chunks_a = rag.search(id_a, "research question method contribution results", top_k=5)
    chunks_b = rag.search(id_b, "research question method contribution results", top_k=5)

    ctx_a = "\n\n".join(c["text"] for c in chunks_a)
    ctx_b = "\n\n".join(c["text"] for c in chunks_b)

    prompt = (
        f"请从研究问题、方法、实验、贡献、局限性五个维度对比以下两篇论文。\n\n"
        f"【论文A】{pa.title}\n作者：{pa.authors}\n摘要：{(pa.abstract or '')[:500]}\n内容：{ctx_a[:2000]}\n\n"
        f"【论文B】{pb.title}\n作者：{pb.authors}\n摘要：{(pb.abstract or '')[:500]}\n内容：{ctx_b[:2000]}\n\n"
        "用Markdown表格+文字说明呈现对比结果。"
    )
    return llm.chat([{"role": "user", "content": prompt}], max_tokens=2048)


# ── Tab 5: Knowledge Base ──────────────────────────

def handle_list_papers():
    papers = long_term.get_all_papers()
    if not papers:
        return "暂无论文，请先在「论文导入」页面上传。"
    rows = [
        f"| {p['id']} | {p['title'][:60]} | {p['authors'][:40]} | {p['source']} | {p['chunk_count']} | {p['created_at'][:19]} |"
        for p in papers
    ]
    header = "| ID | 标题 | 作者 | 来源 | 切片数 | 导入时间 |\n|---|------|------|------|--------|----------|\n"
    return header + "\n".join(rows)


def handle_delete_paper(paper_id):
    try:
        pid = int(paper_id)
    except (ValueError, TypeError):
        return f"请输入有效的数字 ID，收到: {paper_id}"
    long_term.delete_paper(pid)
    rag.delete_paper(pid)
    return f"已删除论文 ID={pid}"


# ── Tab 2 extra: refresh dropdown ─────────────────

def refresh_dropdown():
    choices = _refresh_paper_choices()
    return gr.update(choices=choices)


# ── Gradio Blocks ──────────────────────────────────

THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="gray",
)

with gr.Blocks(title="学术论文智能研读 Agent") as demo:
    gr.Markdown(
        """# 📚 学术论文智能研读 Agent
        **核心能力**：论文解析 · 向量检索问答 · 自动摘要 · 跨论文对比 · 知识库管理
        """
    )

    with gr.Tabs():
        # ── Tab 1: Import ─────────────────────────
        with gr.TabItem("📄 论文导入"):
            gr.Markdown("### 上传论文 PDF 或通过 arXiv 链接获取")
            with gr.Row():
                pdf_file = gr.File(label="📤 上传 PDF", file_types=[".pdf"], scale=1)
                arxiv_url = gr.Textbox(label="🔗 arXiv 链接或 ID", placeholder="https://arxiv.org/abs/2301.12345", scale=1)

            with gr.Row():
                pdf_btn = gr.Button("解析 PDF", variant="primary", size="sm")
                arxiv_btn = gr.Button("获取 arXiv 论文", variant="secondary", size="sm")

            paper_meta = gr.Markdown("### 解析结果将显示在这里")

            # Hidden state
            ft_state = gr.State("")
            abs_state = gr.State("")

            with gr.Row():
                title_edit = gr.Textbox(label="标题（可修改）")
                author_edit = gr.Textbox(label="作者（可修改）")

            source_choice = gr.Radio(choices=["pdf", "arxiv"], label="来源", value="pdf")
            add_btn = gr.Button("➕ 加入知识库", variant="secondary")
            add_msg = gr.Textbox(label="操作状态", interactive=False)

            pdf_btn.click(handle_pdf, [pdf_file], [paper_meta, ft_state, title_edit, author_edit, abs_state, add_msg])
            arxiv_btn.click(handle_arxiv, [arxiv_url], [paper_meta, ft_state, title_edit, author_edit, abs_state, add_msg])
            add_btn.click(handle_add_to_kb, [ft_state, title_edit, author_edit, abs_state, source_choice], [add_msg])

        # ── Tab 2: Q&A ─────────────────────────────
        with gr.TabItem("💬 论文问答"):
            with gr.Row():
                with gr.Column(scale=1):
                    qa_selector = gr.Dropdown(
                        label="选择论文",
                        choices=_refresh_paper_choices(),
                        interactive=True,
                    )
                    qa_refresh = gr.Button("🔄 刷新列表", size="sm")

            chatbot = gr.Chatbot(label="对话记录", height=480)
            msg_box = gr.Textbox(label="输入你的问题", placeholder="例如：这篇论文的核心创新点是什么？方法部分的流程是怎样的？")

            with gr.Row():
                send_btn = gr.Button("发送", variant="primary")
                clear_btn = gr.Button("清空对话", size="sm")

            qa_refresh.click(refresh_dropdown, [], [qa_selector])
            send_btn.click(handle_chat, [msg_box, chatbot, qa_selector], [msg_box, chatbot])
            msg_box.submit(handle_chat, [msg_box, chatbot, qa_selector], [msg_box, chatbot])
            clear_btn.click(lambda: ([], None), [], [chatbot, msg_box])

        # ── Tab 3: Summary ─────────────────────────
        with gr.TabItem("📝 摘要生成"):
            with gr.Row():
                sum_selector = gr.Dropdown(
                    label="选择论文",
                    choices=_refresh_paper_choices(),
                    interactive=True,
                )
                sum_refresh = gr.Button("🔄 刷新", size="sm")

            granularity = gr.Radio(
                choices=["一句话梗概", "段落级精炼", "结构化长摘要"],
                label="摘要粒度",
                value="段落级精炼",
            )
            sum_btn = gr.Button("⚡ 生成摘要", variant="primary")
            sum_out = gr.Markdown("### 摘要将显示在这里")

            sum_refresh.click(refresh_dropdown, [], [sum_selector])
            sum_btn.click(handle_summary, [sum_selector, granularity], [sum_out])

        # ── Tab 4: Comparison ──────────────────────
        with gr.TabItem("🔍 论文对比"):
            with gr.Row():
                cmp_a = gr.Dropdown(label="论文 A", choices=_refresh_paper_choices(), interactive=True)
                cmp_b = gr.Dropdown(label="论文 B", choices=_refresh_paper_choices(), interactive=True)
                cmp_refresh = gr.Button("🔄 刷新", size="sm")

            cmp_btn = gr.Button("⚖️ 开始对比分析", variant="primary")
            cmp_out = gr.Markdown("### 对比结果将显示在这里")

            cmp_refresh.click(refresh_dropdown, [], [cmp_a, cmp_b])
            cmp_btn.click(handle_compare, [cmp_a, cmp_b], [cmp_out])

        # ── Tab 5: Knowledge Base ──────────────────
        with gr.TabItem("📚 知识库管理"):
            kb_refresh = gr.Button("🔄 刷新论文列表", variant="secondary")
            kb_table = gr.Markdown("点击刷新查看知识库中的论文")
            kb_refresh.click(handle_list_papers, [], [kb_table])

            with gr.Row():
                del_input = gr.Textbox(label="输入要删除的论文 ID")
                del_btn = gr.Button("🗑️ 删除", variant="stop", size="sm")
                del_msg = gr.Textbox(label="结果", interactive=False)

            del_btn.click(handle_delete_paper, [del_input], [del_msg])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=THEME)

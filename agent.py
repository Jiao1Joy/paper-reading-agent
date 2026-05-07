"""
Core Agent — implements a ReAct-style loop:
  1. Observe  (user question + available tools)
  2. Think    (LLM decides next action)
  3. Act      (execute tool)
  4. Reflect  (synthesize final answer)
"""

import json
from config import MAX_AGENT_ITERATIONS
from llm import llm
from memory import short_term, long_term
from rag import rag
from tools import web_search

TOOLS_SCHEMA = [
    {
        "name": "search_paper",
        "description": "Search the current paper for semantically relevant text passages. Use whenever the user asks about the paper's content.",
        "parameters": {"query": "a natural-language search query"},
    },
    {
        "name": "web_search",
        "description": "Search the internet for concepts, definitions, related work or external knowledge.",
        "parameters": {"query": "search keywords"},
    },
    {
        "name": "get_paper_meta",
        "description": "Return the paper's title, authors, abstract, and section list.",
        "parameters": {},
    },
    {
        "name": "search_user_notes",
        "description": "Search the user's saved notes and summaries for this paper.",
        "parameters": {"paper_id": "paper id"},
    },
]


class PaperAgent:
    """ReAct agent for academic paper reading."""

    def run(self, user_message, paper_id=None):
        short_term.add("user", user_message)

        paper = long_term.get_paper(paper_id) if paper_id else None
        paper_info = (
            f"Current paper: '{paper.title}' by {paper.authors}.\nAbstract: {(paper.abstract or '')[:500]}"
            if paper else "No paper selected."
        )

        system = (
            "You are an expert academic paper reading assistant. Your job is to help the user "
            "understand research papers by searching their content, looking up concepts, and "
            "synthesising clear, citation-backed answers.\n\n"
            f"{paper_info}\n\n"
            "You have access to tools. Think step by step:\n"
            "1. What does the user want to know?\n"
            "2. What information do I need?\n"
            "3. Which tool(s) give me that information?\n"
            "4. Once I have enough context, answer the user.\n\n"
            "Respond in JSON:\n"
            '  {"action": "tool_name", "params": {...}}  – to use a tool\n'
            '  {"action": "answer", "answer": "..."}       – to give the final answer\n'
            "When answering, cite specific passages (section names, chunk indices) when possible."
        )

        messages = [{"role": "system", "content": system}]
        gathered_context = []

        for i in range(MAX_AGENT_ITERATIONS):
            if i == 0:
                turn_prompt = f"User asks: {user_message}\nDecide your first tool call or answer directly if you already know enough."
            else:
                latest = gathered_context[-1] if gathered_context else "(no result)"
                turn_prompt = (
                    f"Tool result: {json.dumps(latest, ensure_ascii=False)[:1500]}\n\n"
                    f"Decide: call another tool, or answer the user now?"
                )

            messages.append({"role": "user", "content": turn_prompt})

            try:
                decision = llm.chat_json(messages, temperature=0.2)
            except Exception as e:
                break

            action = decision.get("action", "")
            params = decision.get("params", {})

            # ── Terminal action ──────────────────
            if action == "answer":
                answer = decision.get("answer", "")
                short_term.add("assistant", answer)
                return answer

            # ── Tool execution ───────────────────
            result = self._execute(action, params, paper_id)
            gathered_context.append({"tool": action, "result": result})

        # Fallback: synthesise from all gathered context
        fallback_prompt = (
            f"User question: {user_message}\n\n"
            f"Gathered context:\n{json.dumps(gathered_context, ensure_ascii=False)[:4000]}\n\n"
            "Synthesise a complete answer from this context. Cite sources where possible."
        )
        answer = llm.chat([{"role": "user", "content": fallback_prompt}])
        short_term.add("assistant", answer)
        return answer

    # ── Tool Dispatcher ──────────────────────────

    def _execute(self, action, params, paper_id):
        if action == "search_paper":
            return self._tool_search_paper(params.get("query", ""), paper_id)
        elif action == "web_search":
            return self._tool_web_search(params.get("query", ""))
        elif action == "get_paper_meta":
            return self._tool_get_meta(paper_id)
        elif action == "search_user_notes":
            return self._tool_search_notes(paper_id)
        return {"error": f"Unknown tool '{action}'"}

    def _tool_search_paper(self, query, paper_id):
        if not paper_id:
            return {"error": "No paper selected"}
        chunks = rag.search(paper_id, query, top_k=5)
        return [
            {"idx": c["chunk_idx"], "text": c["text"][:400]}
            for c in chunks
        ]

    def _tool_web_search(self, query):
        return web_search(query, max_results=3)

    def _tool_get_meta(self, paper_id):
        if not paper_id:
            return {"error": "No paper selected"}
        p = long_term.get_paper(paper_id)
        if not p:
            return {"error": "Paper not found"}
        return {
            "title": p.title,
            "authors": p.authors,
            "abstract": (p.abstract or "")[:600],
            "chunk_count": p.chunk_count,
        }

    def _tool_search_notes(self, paper_id):
        if not paper_id:
            return {"error": "No paper selected"}
        notes = long_term.get_notes(paper_id)
        return [{"type": n.note_type, "content": n.content[:300]} for n in notes]


agent = PaperAgent()

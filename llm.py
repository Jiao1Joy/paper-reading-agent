import json
from openai import OpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


class LLMClient:
    """Unified LLM client — works with DeepSeek, GPT, or any OpenAI-compatible API."""

    def __init__(self):
        self.client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
        self.model = LLM_MODEL

    def chat(self, messages, temperature=0.3, max_tokens=2048):
        """Return the model's text response for a list of messages."""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content

    def chat_json(self, messages, temperature=0.2, max_tokens=2048):
        """Return parsed JSON.  Appends a 'respond in JSON' system hint automatically."""
        sys_msg = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        messages_with_hint = [
            {"role": "system", "content": sys_msg + "\nYou MUST respond in valid JSON only."},
            *[m for m in messages if m["role"] != "system"],
        ]
        raw = self.chat(messages_with_hint, temperature=temperature, max_tokens=max_tokens)
        # Strip markdown code fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw[:-3]
        return json.loads(raw)

    def chat_stream(self, messages, temperature=0.3, max_tokens=2048):
        """Yield content chunks for streaming output."""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in resp:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content


# Singleton
llm = LLMClient()

"""
LLM clients. The rest of the code only ever calls  llm.chat(messages, tools, json_mode)
and gets back an OpenAI-style assistant message, so the agent loop does not
care which provider is behind it.

Pick a provider with environment variables:

  LLM_PROVIDER=openai   (default) any OpenAI-compatible endpoint, e.g. Ollama
      LLM_BASE_URL  default http://localhost:11434/v1
      LLM_MODEL     default qwen2.5:7b
      LLM_API_KEY   default "ollama" (Ollama ignores it)
      Ollama note: start the server with OLLAMA_CONTEXT_LENGTH=16384 or long
      agent runs silently lose the start of the conversation.

  LLM_PROVIDER=claude   Claude API via the official `anthropic` SDK
      ANTHROPIC_API_KEY  your key (read by the SDK)
      LLM_MODEL          default claude-opus-5-5
      LLM_EFFORT         default medium (low / medium / high / xhigh / max)

Responses are cached on disk keyed by (provider, model, messages, tools,
settings). Same input -> same output, which makes evaluation reruns free and
gives a recorded run to fall back on during the live demo.
"""

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path

import requests

CACHE_DIR = Path("cache") / "llm"
MAX_RETRIES = 3
# Cap on reply length for the OpenAI-compatible path. Without it, qwen2.5:7b once
# got stuck repeating itself and hit the 300 s timeout three times in a row.
# Agent replies are short tool calls, so 2048 tokens never cuts off a normal reply.
MAX_TOKENS = 2048

log = logging.getLogger("llm")


class LLMError(Exception):
    pass


def make_llm(**kwargs):
    """Build the client chosen by LLM_PROVIDER."""
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()
    if provider == "claude":
        return ClaudeLLM(**kwargs)
    if provider == "openai":
        return LLM(**kwargs)
    raise LLMError(f"unknown LLM_PROVIDER {provider!r}; use 'openai' or 'claude'")


class CachedChat:
    """Shared part: the on-disk cache. Subclasses implement _send(body)."""
    provider = "base"
    use_cache = True

    def chat(self, messages, tools=None, json_mode=False):
        """Send a conversation, return the assistant message as a dict:
        {"role": "assistant", "content": str | None, "tool_calls": [...] (optional)}
        """
        body = {"provider": self.provider, "model": self.model, "messages": messages,
                "tools": tools, "json_mode": json_mode, **self.settings()}
        key = hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()
        cache_file = CACHE_DIR / f"{key}.json"
        if self.use_cache and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            # An empty reply to a tool request is the "Ollama dropped the tool call" case,
            # saved before the retry in LLM._send existed: ask again instead of replaying it.
            if not (tools and not (cached.get("content") or "").strip() and not cached.get("tool_calls")):
                return cached

        message = self._send(messages, tools, json_mode)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(message, ensure_ascii=False), encoding="utf-8")
        return message


# =================================================================== OpenAI-compatible (Ollama)

class LLM(CachedChat):
    """Any OpenAI-compatible /chat/completions endpoint, called with plain requests."""
    provider = "openai"

    def __init__(self, model=None, base_url=None, api_key=None,
                 temperature=0.0, seed=0, use_cache=True):
        self.model = model or os.environ.get("LLM_MODEL", "qwen2.5:7b")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "ollama")
        self.temperature = temperature  # 0 = as repeatable as possible
        self.seed = seed
        self.use_cache = use_cache

    def settings(self):
        return {"temperature": self.temperature, "seed": self.seed, "max_tokens": MAX_TOKENS}

    def _send(self, messages, tools, json_mode):
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature, "seed": self.seed, "max_tokens": MAX_TOKENS}
        if tools:
            body["tools"] = tools
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(MAX_RETRIES):
            try:
                response = requests.post(url, json=body, headers=headers, timeout=300)
            except requests.ConnectionError:
                raise LLMError(f"cannot reach {self.base_url}. Is Ollama running (`ollama serve`)?")
            except requests.Timeout:
                log.warning("LLM timeout (attempt %d)", attempt + 1)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                wait = 2 ** (attempt + 1)
                log.warning("LLM HTTP %d (attempt %d), retrying in %ss",
                            response.status_code, attempt + 1, wait)
                time.sleep(wait)
                continue
            if response.status_code >= 400:
                raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")

            data = response.json()
            message = data["choices"][0]["message"]
            # Keep only the fields we send back later; providers add extras.
            clean = {"role": "assistant", "content": message.get("content")}
            if message.get("tool_calls"):
                clean["tool_calls"] = [
                    {"id": call.get("id") or f"call_{i}", "type": "function",
                     "function": {"name": call["function"]["name"],
                                  "arguments": call["function"]["arguments"]}}
                    for i, call in enumerate(message["tool_calls"])]
            swallowed = (tools and not (clean["content"] or "").strip() and not clean.get("tool_calls")
                         and (data.get("usage") or {}).get("completion_tokens", 0) > 0)
            if swallowed:
                return self._send_tools_as_text(messages, tools)
            return clean
        raise LLMError(f"LLM request failed after {MAX_RETRIES} attempts")

    def _send_tools_as_text(self, messages, tools):
        """Ask again WITHOUT Ollama's tool parsing, so the model's tool call comes back as text.

        Found by replaying conversations (Nov 16 and Nov 28): Ollama 0.40 sometimes returns an
        EMPTY reply although the model generated tokens: it could not parse the tool call and
        dropped it, with no error. Without a `tools` field Ollama parses nothing, so the tool
        list goes into the system prompt in qwen's own <tools> wording and the model writes
        "<tool_call>{...}</tool_call>" as plain text. agent.extract_tool_calls already accepts
        a tool call written as text, and parse_json repairs a missing closing bracket."""
        retry = [dict(m) for m in messages]
        retry[0]["content"] = (retry[0].get("content") or "") + tools_as_text(tools)
        body = {"model": self.model, "messages": retry, "temperature": self.temperature,
                "seed": self.seed, "max_tokens": MAX_TOKENS}
        log.info("empty reply although tokens were generated: retrying with the tools as text")
        try:
            response = requests.post(f"{self.base_url}/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {self.api_key}"}, timeout=300)
        except requests.RequestException:
            raise LLMError(f"cannot reach {self.base_url}. Is Ollama running (`ollama serve`)?")
        if response.status_code >= 400:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
        return {"role": "assistant", "content": response.json()["choices"][0]["message"].get("content")}


# =================================================================== Claude

class ClaudeLLM(CachedChat):
    """Claude via the official SDK's Messages API.

    The agent speaks the OpenAI message format, so this class translates in
    both directions (to_claude_request / from_claude_response). One catch:
    Claude's replies can contain thinking blocks that must be sent back
    UNCHANGED on later turns. So each assistant message keeps the original
    blocks in "_claude_content", and to_claude_request replays those.
    """
    provider = "claude"

    def __init__(self, model=None, effort=None, use_cache=True, client=None):
        import anthropic  # imported here so Ollama-only setups do not need the package
        self.model = model or os.environ.get("LLM_MODEL", "claude-opus-5-5")
        self.effort = effort or os.environ.get("LLM_EFFORT", "medium")
        self.use_cache = use_cache
        self.anthropic = anthropic
        # The SDK reads ANTHROPIC_API_KEY itself and retries 429/5xx with backoff.
        self.client = client or anthropic.Anthropic(max_retries=4)

    def settings(self):
        return {"effort": self.effort}

    def _send(self, messages, tools, json_mode):
        system, claude_messages = to_claude_request(messages)
        params = {
            "model": self.model,
            "max_tokens": 16000,
            "messages": claude_messages,
            # No temperature/seed: current Claude models reject them.
            # Reproducibility comes from the response cache instead.
            "output_config": {"effort": self.effort},
            # If a safety filter wrongly declines, retry on a fallback model
            # inside the same call instead of failing the run.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if system:
            params["system"] = system
        if tools:
            params["tools"] = [to_claude_tool(t) for t in tools]
        # json_mode: every JSON prompt in this project already says "reply with
        # JSON only", and parse_json tolerates fences, so nothing extra is sent.

        a = self.anthropic
        try:
            response = self.client.beta.messages.create(**params)
        except a.AuthenticationError:
            raise LLMError("Claude rejected the API key. Is ANTHROPIC_API_KEY set correctly?")
        except a.APIConnectionError:
            raise LLMError("cannot reach the Claude API (network problem)")
        except a.APIStatusError as error:
            raise LLMError(f"Claude API error {error.status_code}: {error.message}")

        if response.stop_reason == "refusal":
            log.warning("Claude declined the request: %s", response.stop_details)
        return from_claude_response(response.to_dict())


def to_claude_tool(tool):
    """OpenAI tool schema -> Claude tool schema (same JSON Schema, different wrapper)."""
    fn = tool["function"]
    return {"name": fn["name"], "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}}}


def to_claude_request(messages):
    """OpenAI-style messages -> (system_text, Claude messages).

    Differences handled:
      - system messages become the separate `system` field
      - assistant tool_calls become tool_use blocks (or the saved original blocks)
      - role "tool" results become tool_result blocks inside a USER message,
        all results of one turn in the same message
    """
    system_parts, out = [], []

    def add_user_block(block):
        # Merge into the previous user message so tool results (and any text
        # after them) stay in one turn, as the API expects.
        if out and out[-1]["role"] == "user":
            out[-1]["content"].append(block)
        else:
            out.append({"role": "user", "content": [block]})

    for m in messages:
        if m["role"] == "system":
            system_parts.append(m["content"])
        elif m["role"] == "user":
            add_user_block({"type": "text", "text": m["content"]})
        elif m["role"] == "tool":
            add_user_block({"type": "tool_result", "tool_use_id": m["tool_call_id"],
                            "content": m["content"]})
        elif m["role"] == "assistant":
            if m.get("_claude_content"):
                content = m["_claude_content"]  # replay unchanged (keeps thinking blocks)
            else:
                content = []
                if m.get("content"):
                    content.append({"type": "text", "text": m["content"]})
                for call in m.get("tool_calls") or []:
                    args = call["function"]["arguments"]
                    content.append({"type": "tool_use", "id": call["id"],
                                    "name": call["function"]["name"],
                                    "input": args if isinstance(args, dict) else json.loads(args or "{}")})
            out.append({"role": "assistant", "content": content})
    return "\n\n".join(system_parts), out


def from_claude_response(response):
    """Claude response dict -> OpenAI-style assistant message (+ original blocks)."""
    blocks = response["content"]
    text = "".join(b["text"] for b in blocks if b["type"] == "text")
    message = {"role": "assistant", "content": text or None, "_claude_content": blocks}
    calls = [{"id": b["id"], "type": "function",
              "function": {"name": b["name"], "arguments": b["input"]}}
             for b in blocks if b["type"] == "tool_use"]
    if calls:
        message["tool_calls"] = calls
    return message


# =================================================================== helpers

def tools_as_text(tools):
    """The tool list in qwen2.5's own chat-template wording, for a request sent without `tools`."""
    lines = "\n".join(json.dumps(tool) for tool in tools)
    return ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{lines}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments "
            "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')


def parse_json(text):
    """Parse JSON from model text, tolerating ```json fences, <tool_call> tags and chatter
    around it, and a missing closing bracket at the end. Returns None if nothing parses."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if "\n" in text else text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return None
    # The outermost {...} block, then the same text with missing closers added
    # (qwen2.5:7b once wrote a whole tool call and left out its final "}").
    end = text.rfind("}")
    for candidate in ([text[start:end + 1]] if end > start else []) + [_close_brackets(text[start:])]:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _close_brackets(text):
    """Drop a trailing </tool_call> tag, then append the closers that are still open
    (brackets inside JSON strings do not count)."""
    text = re.sub(r"\s*</tool_call>\s*$", "", text.strip())
    stack, in_string, escaped = [], False, False
    for ch in text:
        if in_string:
            escaped = ch == "\\" and not escaped
            if ch == '"' and not escaped:
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return text + "".join(reversed(stack))

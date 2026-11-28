"""llm_client.py -- one reliable entry point for every chat-completion call in the Copilot.

Default: the offline mock (mock_llm.post). Set LLM_MODE=live to send the same payload to a real
OpenRouter-compatible endpoint with requests.post; the key is read from LLM_API_KEY (keep it in .env, never in code).
Optional: LLM_URL overrides the live endpoint (default https://openrouter.ai/api/v1/chat/completions).
"""
import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
STATS = {"rate_limited": 0, "length": 0}  # rate-limited responses recovered, truncated replies seen
log = logging.getLogger("llm_client")


class LLMError(RuntimeError):
    """A non-retryable or exhausted chat-API error; .status holds the HTTP status code."""

    def __init__(self, status, message):
        """Store the status code and build a readable message."""
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def _transport():
    """Return (post function, url, api key) for the configured mode."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests  # only needed for the optional live mode
        key = os.environ.get("LLM_API_KEY", "")
        if not key:
            raise LLMError(401, "LLM_MODE=live but LLM_API_KEY is not set")
        return requests.post, os.environ.get("LLM_URL", mock_llm.URL), key
    return mock_llm.post, mock_llm.URL, "mock-key"


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, headers=None):
    """Send `messages` and return the reply text.

    Retries only on 429 (at most 3 retries, waiting BASE_DELAY * 2**n before retry n); raises LLMError at once for
    400, 401, 404 or any other non-200 status. Logs a warning and counts it in STATS when finish_reason is "length".
    `url` and `headers` override the defaults; they exist only to demonstrate the 404 and 401 paths.
    """
    post, default_url, key = _transport()
    if headers is None:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    for attempt in range(MAX_RETRIES + 1):
        resp = post(url or default_url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                STATS["length"] += 1
                log.warning("reply truncated: finish_reason='length' (max_tokens=%s)", max_tokens)
            return choice["message"]["content"]
        if resp.status_code == 429 and attempt < MAX_RETRIES:
            STATS["rate_limited"] += 1
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        try:
            msg = resp.json().get("error", {}).get("message", resp.text)
        except ValueError:
            msg = resp.text
        raise LLMError(resp.status_code, msg)
    raise AssertionError("unreachable")



ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def to_api_messages(prompt):
    """Convert a LangChain prompt value (or a list of LangChain / dict messages) to chat-API message dicts."""
    msgs = prompt.to_messages() if hasattr(prompt, "to_messages") else prompt
    return [m if isinstance(m, dict) else {"role": ROLE[m.type], "content": m.content} for m in msgs]


def llm_step(prompt):
    """The plain function used inside LangChain chains: prompt value in, reply text out (via call_llm)."""
    return call_llm(to_api_messages(prompt))

"""Open models running on this computer through Ollama (https://ollama.com).

LocalClient has the same shape as the Claude client in backend.py
(client.messages.create(...) -> response with .content), so the rest of recall.
doesn't need to know which one is answering.
"""
import json
import os
import threading
import urllib.error
import urllib.request

BASE_URL = os.environ.get("RECALL_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
ANSWER_TIMEOUT_SECONDS = 900  # a laptop without a graphics card can be slow
MAX_CONTEXT = 32768
MAX_ANSWER = 6000

NOT_RUNNING = "Ollama isn't running. Open the Ollama app (or get it from ollama.com), then try again."
NO_MODEL = "Pick a local model in Settings first."
TEXT_ONLY = ("Local models can only read text here. For PDFs and screenshots, switch to Claude in Settings, "
             "or paste the text instead.")
TOO_LONG = "That's too much text for a local model. Use a shorter piece, or switch to Claude in Settings."

# One request at a time: Ollama would queue them anyway, and waiting in its
# queue would count against the time limit.
_TURN = threading.Lock()
# Straight to this computer, even when the system uses a proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _ask(path, payload=None, timeout=5):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(BASE_URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with _OPENER.open(request, timeout=timeout) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            detail = str(json.loads(e.read().decode("utf-8")).get("error"))
        except (ValueError, AttributeError):
            detail = f"error {e.code}"
        raise RuntimeError(f"Ollama couldn't answer: {detail}")
    except TimeoutError:
        raise TimeoutError("The local model took too long to answer. Try a smaller model or a shorter request.")
    except (OSError, ValueError) as e:
        if isinstance(getattr(e, "reason", None), TimeoutError):
            raise TimeoutError("The local model took too long to answer. Try a smaller model or a shorter request.")
        raise RuntimeError(NOT_RUNNING)


def list_models():
    """Names of the installed models that can write text on this computer.
    Leaves out embedding models and Ollama's cloud models, which run elsewhere."""
    names = []
    for m in _ask("/api/tags").get("models") or []:
        name = m.get("name") or ""
        if name and "embed" not in name.lower() and not name.endswith("cloud") and not m.get("remote_host"):
            names.append(name)
    return sorted(names)


def _plain_text(content):
    if isinstance(content, str):
        return content
    if any(block.get("type") != "text" for block in content):
        raise RuntimeError(TEXT_ONLY)
    return "\n\n".join(block.get("text", "") for block in content)


def _context_for(text):
    """Room for the prompt and the answer. Ollama silently drops the start of a
    prompt that doesn't fit, so ask for enough and refuse what can't fit."""
    needed = len(text) // 3 + MAX_ANSWER
    if needed > MAX_CONTEXT:
        raise RuntimeError(TOO_LONG)
    return max(8192, -(-needed // 4096) * 4096)


class _Block:
    def __init__(self, text):
        self.type, self.text = "text", text


class _Response:
    def __init__(self, text, stop_reason):
        self.content = [_Block(text)] if text else []
        self.stop_reason = stop_reason


class _Messages:
    def __init__(self, model, system):
        self._model, self._system = model, system

    def create(self, messages=None, json_only=False, **_ignored):
        text = _plain_text((messages or [{}])[-1].get("content", ""))
        payload = {
            "model": self._model,
            "messages": [{"role": "system", "content": self._system}, {"role": "user", "content": text}],
            "stream": False,
            "think": False,
            "options": {"num_ctx": _context_for(self._system + text), "num_predict": MAX_ANSWER, "temperature": 0.4},
        }
        if json_only:
            payload["format"] = "json"
        with _TURN:
            try:
                reply = _ask("/api/chat", payload, ANSWER_TIMEOUT_SECONDS)
            except RuntimeError as e:
                if "think" not in str(e).lower():
                    raise
                del payload["think"]  # some models don't accept the switch
                reply = _ask("/api/chat", payload, ANSWER_TIMEOUT_SECONDS)
        answer = (reply.get("message") or {}).get("content") or ""
        return _Response(answer.strip(), "max_tokens" if reply.get("done_reason") == "length" else "end_turn")


class LocalClient:
    is_local = True

    def __init__(self, model, system):
        if not model:
            raise RuntimeError(NO_MODEL)
        self.messages = _Messages(model, system)

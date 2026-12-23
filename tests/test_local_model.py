"""The Ollama option, against a small stand-in server. Needs neither Ollama nor the internet."""
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as app_module  # noqa: E402
import backend  # noqa: E402
import labs  # noqa: E402
import local_model  # noqa: E402


class FakeOllama:
    def __init__(self):
        self.requests, self.rejects_think, self.bad_replies = [], False, 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send(200, {"models": [{"name": "qwen3:8b"}, {"name": "nomic-embed-text:latest"},
                                           {"name": "big:cloud", "remote_host": "https://ollama.com"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                if body["model"] == "missing":
                    return self.send(404, {"error": "model 'missing' not found"})
                if fake.rejects_think and "think" in body:
                    return self.send(400, {"error": "\"qwen3:8b\" does not support thinking"})
                self.send(200, {"message": {"role": "assistant", "content": fake.answer(body)}, "done_reason": "stop"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def answer(self, body):
        prompt = body["messages"][-1]["content"]
        if "Plan it." in prompt:
            return json.dumps({"title": "Adding", "topics": [{"name": f"Topic {i}", "idea": "Add."} for i in range(5)]})
        if "practice problems for one topic" in prompt:
            if self.bad_replies:
                self.bad_replies -= 1
                return "Sure! Here are some problems"
            n = len(self.requests) + 10
            return json.dumps({"problems": [{"title": f"Add {n}", "prompt": f"What is {n} + 1?", "solution": ["Add."],
                                             "steps": [{"type": "input", "ask": "Total?", "answers": [str(n + 1)], "calc": f"{n}+1"}]}]})
        return "ok"


@pytest.fixture
def ollama(tmp_path, monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr(local_model, "BASE_URL", fake.url)
    monkeypatch.setattr(backend, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(backend, "DATA_PATH", str(tmp_path / "quiz_data.json"))
    monkeypatch.setattr(backend, "find_claude_executable", lambda: None)
    backend.save_ui_settings({"provider": "ollama", "local_model": "qwen3:8b"})
    yield fake
    fake.server.shutdown()


def test_claude_stays_the_default(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "SETTINGS_PATH", str(tmp_path / "none.json"))
    monkeypatch.setattr(backend, "find_claude_executable", lambda: __file__)
    assert not backend.using_local_model()
    assert isinstance(backend._make_client(), backend._ClaudeCodeClient)
    assert backend.clean_ui_settings({"provider": "x", "local_model": "a b\n"})["local_model"] is None


def test_lists_only_models_that_write_text_on_this_computer(ollama):
    assert app_module.app.test_client().get("/api/local-models").json == {"models": ["qwen3:8b"]}


def test_builds_a_lab_one_problem_at_a_time_without_claude(ollama):
    ollama.bad_replies = 2
    client = app_module.app.test_client()
    made = client.post("/api/labs", json={"request": "adding"})
    assert made.status_code == 200, made.json
    lab = labs.all_labs(backend.load_quiz_data())[made.json["id"]]
    assert [len(t["problems"]) for t in lab["topics"]] == [3] * labs.MAX_TOPICS_LOCAL
    asked = [r for r in ollama.requests if "practice problems for one topic" in r["messages"][-1]["content"]]
    assert all(re.search(r"Write 1 practice", r["messages"][-1]["content"]) and r["format"] == "json" for r in asked)


def test_asks_for_enough_room_and_refuses_what_cannot_fit(ollama):
    client = backend._make_client()
    client.messages.create(messages=[{"role": "user", "content": "x" * 30000}])
    assert ollama.requests[-1]["options"]["num_ctx"] >= 30000 // 3 + local_model.MAX_ANSWER
    sent = len(ollama.requests)
    with pytest.raises(RuntimeError, match="too much text"):
        client.messages.create(messages=[{"role": "user", "content": "x" * 200000}])
    assert len(ollama.requests) == sent


def test_models_without_the_think_switch_still_work(ollama):
    ollama.rejects_think = True
    assert backend.check_claude_connection() == (True, None)


def test_problems_are_explained_in_plain_words(ollama, monkeypatch):
    pdf = [{"type": "document", "source": {}}, {"type": "text", "text": "Summarize"}]
    with pytest.raises(RuntimeError, match="switch to Claude"):
        backend._make_client().messages.create(messages=[{"role": "user", "content": pdf}])
    backend.save_ui_settings({"provider": "ollama", "local_model": "missing"})
    assert "not found" in backend.check_claude_connection()[1]
    backend.save_ui_settings({"provider": "ollama"})
    assert backend.check_claude_connection() == (False, local_model.NO_MODEL)
    backend.save_ui_settings({"provider": "ollama", "local_model": "qwen3:8b"})
    monkeypatch.setattr(local_model, "BASE_URL", "http://127.0.0.1:9")
    reply = app_module.app.test_client().post("/api/labs", json={"request": "adding"})
    assert reply.json["error"] == local_model.NOT_RUNNING


def test_a_slow_model_stops_in_time_and_keeps_what_it_has(ollama, monkeypatch):
    monkeypatch.setattr(labs, "LOCAL_SECONDS", 0)
    lab = labs.build_lab("adding", backend._make_client())
    assert [len(t["problems"]) for t in lab["topics"]] == [1] * labs.MAX_TOPICS_LOCAL
    assert app_module.app.test_client().get("/api/lab-progress").json == {"text": ""}


def test_each_attempt_is_pointed_somewhere_new(ollama):
    labs.write_problems("adding", {"name": "Adding"}, "", backend._make_client(), count=3)
    places = [re.search(r"set it in: ([^.]+)", r["messages"][-1]["content"]).group(1) for r in ollama.requests]
    assert len(set(places)) == len(places) == 3

"""Labs: checking what Claude writes, grading, and the routes. No network and no Claude needed."""
import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as app_module  # noqa: E402
import backend  # noqa: E402
import labs  # noqa: E402


def choice(**kw):
    return {"type": "choice", "ask": "Which method?", "options": ["Add", "Multiply", "Divide"], "answer": "Multiply",
            "hint": "Think about each layer.", "why": "Every shirt goes with every pair.", **kw}


def number(**kw):
    return {"type": "input", "ask": "How many outfits?", "answers": ["12"], "calc": "3*4", "unit": "outfits",
            "hint": "3 for each of 4.", "why": "3 times 4.", **kw}


def problem(title="Outfits", **kw):
    return {"title": title, "prompt": f"{title}: 3 shirts, 4 pairs of trousers.", "steps": [choice(), number()], "solution": ["3 * 4 = 12"], **kw}


class FakeClaude:
    """Answers like Claude would: an outline first, then problems. Records every prompt."""

    def __init__(self, problems=None, fail_topics=()):
        self.prompts, self.count, self.problems, self.fail_topics = [], 0, problems, fail_topics
        self.messages = self

    def create(self, messages, **_):
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        if "Plan it." in prompt:
            reply = {"title": "Counting basics", "topics": [{"name": "Outfits", "idea": "Multiply.", "focus": "x"},
                                                            {"name": "Menus", "idea": "Multiply again.", "focus": "y"}]}
        elif "Tutor:" in prompt:
            return backend._Response("Because each shirt pairs with every pair.", "end_turn")
        elif any(f"TOPIC: {t}" in prompt for t in self.fail_topics):
            reply = {"problems": [{"title": "broken"}]}
        else:
            self.count += 1
            reply = {"problems": self.problems or [problem(f"P{self.count * 10 + i}") for i in range(3)]}
        return backend._Response(json.dumps(reply), "end_turn")


# ---------------- checking ----------------

def test_choice_answer_survives_shuffling():
    for seed in range(10):
        step = labs.clean_step(choice(), random.Random(seed))
        assert step["options"][step["answer"]] == "Multiply"


@pytest.mark.parametrize("bad", [
    choice(answer="Subtract"), choice(options=["Multiply"]), choice(options=["Multiply", "multiply "]), choice(ask=""),
    number(answers=[]), number(answers=["13"]), number(answers=["12", "14"]), number(answers=["twelve"]),
    {"type": "essay", "ask": "Discuss"}, "not a step", None,
])
def test_unusable_steps_are_rejected(bad):
    assert labs.clean_step(bad) is None


def test_wrong_arithmetic_sinks_the_whole_problem():
    assert labs.clean_problem(problem(steps=[choice(), number(answers=["11"])])) is None
    assert labs.clean_problem(problem()) is not None


def test_answers_without_a_calculation_are_allowed():
    assert labs.clean_step(number(answers=["mitosis"], calc="", unit=""))["answers"] == ["mitosis"]


# ---------------- grading ----------------

def test_number_can_be_typed_as_an_expression_or_with_its_unit():
    step = labs.clean_step(number())
    for given in ("12", "3*4", "12 outfits", " 12.0 "):
        assert labs.check_step(step, given), given
    for given in ("", "13", "outfits", None, "12.04"):
        assert not labs.check_step(step, given), given


def test_decimals_may_be_rounded_but_whole_numbers_may_not():
    third = labs.clean_step(number(answers=["0.33"], calc="1/3", unit=""))
    for given in ("0.33", "0.3333", "1/3"):
        assert labs.check_step(third, given), given
    for given in ("0.3", "0.34", "0.4"):
        assert not labs.check_step(third, given), given
    big = labs.clean_step(number(answers=["1000"], calc="10^3", unit=""))
    assert labs.check_step(big, "1,000") and not labs.check_step(big, "1001")


def test_choice_needs_the_right_index():
    step = labs.clean_step(choice())
    assert labs.check_step(step, step["answer"])
    assert not labs.check_step(step, (step["answer"] + 1) % 3)
    assert not labs.check_step(step, str(step["answer"])) and not labs.check_step(step, True if step["answer"] != 1 else False)


# ---------------- building ----------------

def test_build_uses_the_request_and_the_material():
    claude = FakeClaude()
    lab = labs.build_lab("counting outfits", claude, source="Chapter text", material_title="Notes")
    assert [len(t["problems"]) for t in lab["topics"]] == [3, 3]
    assert all("counting outfits" in p and "Chapter text" in p for p in claude.prompts)


def test_a_failed_topic_is_dropped_but_not_the_lab():
    lab = labs.build_lab("counting", FakeClaude(fail_topics=["Menus"]))
    assert [t["name"] for t in lab["topics"]] == ["Outfits"]


def test_a_lab_with_nothing_usable_is_an_error():
    with pytest.raises(labs.LabError):
        labs.build_lab("counting", FakeClaude(fail_topics=["Outfits", "Menus"]))
    with pytest.raises(labs.LabError):
        labs.build_lab("  ", FakeClaude())


def test_repeated_problems_are_kept_once():
    lab = labs.build_lab("counting", FakeClaude(problems=[problem("Same"), problem("Same")]))
    assert [len(t["problems"]) for t in lab["topics"]] == [1, 1]


def test_progress_never_goes_backwards():
    lab = {"progress": {}}
    labs.record(lab, "a", "guided", True)
    labs.record(lab, "a", "guided", False)
    labs.record(lab, "a", "guided", True)
    labs.record(lab, "a", "challenge", True)
    assert lab["progress"]["a"] == {"guided": "clean", "challenge": True}


# ---------------- routes ----------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "DATA_PATH", str(tmp_path / "quiz_data.json"))
    monkeypatch.setattr(backend, "get_api_key", lambda: "claude")
    fake = FakeClaude()
    monkeypatch.setattr(backend, "_make_client", lambda *_: fake)
    return app_module.app.test_client()


def test_a_new_install_has_no_labs(client):
    assert client.get("/api/labs").json == {"labs": []}


def test_whole_flow(client):
    lab_id = client.post("/api/labs", json={"request": "outfits"}).json["id"]
    view = client.get(f"/api/labs/{lab_id}").json
    pid = view["topic_list"][0]["problems"][0]["id"]
    base = f"/api/labs/{lab_id}/problems/{pid}"

    page = client.get(base).get_data(as_text=True)
    for secret in ("answer", "calc", "solution", "why", "Think about each layer"):
        assert secret not in page

    assert client.post(base + "/check", json={"step": 1, "given": "11"}).json == {"correct": False}
    assert client.post(base + "/check", json={"step": 1, "given": "12"}).json["answer"] == "12 outfits"
    assert client.post(base + "/hint", json={"step": 0}).json["hint"]
    assert client.post(base + "/reveal", json={"step": 0}).json["answer"] == "Multiply"
    assert client.post(base + "/check", json={"step": 9, "given": "1"}).status_code == 400
    assert client.post(base + "/ask", json={"question": "why?", "step": 0}).json["answer"]
    assert client.post(base + "/finish", json={"mode": "guided", "solved": True}).json["solution"]
    assert client.get("/api/labs").json["labs"][0]["done"] == 1

    tid = view["topic_list"][0]["id"]
    assert client.post(f"/api/labs/{lab_id}/topics/{tid}/more").json["added"] == 3
    assert client.post(f"/api/labs/{lab_id}/topics", json={"request": "harder"}).json["added"] == 2
    assert client.get(f"/api/labs/{lab_id}").json["problems"] == 15

    assert client.delete(f"/api/labs/{lab_id}").json["ok"]
    assert client.get(f"/api/labs/{lab_id}").status_code == 404


def test_missing_claude_is_explained(client, monkeypatch):
    monkeypatch.setattr(backend, "get_api_key", lambda: None)
    reply = client.post("/api/labs", json={"request": "outfits"})
    assert reply.status_code == 400 and "Claude" in reply.json["error"]


class _Scripted:
    """Stands in for Claude: gives back each reply in turn, or raises it."""
    def __init__(self, *replies):
        self.replies, self.messages = list(replies), self

    def create(self, **_):
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return backend._Response(json.dumps(reply), "end_turn")


def _trace(code, printed):
    return {"title": f"Prints {printed}", "prompt": "What does this program print?", "code": code,
            "steps": [{"type": "input", "ask": "What is printed?", "answers": [printed]}], "solution": [printed]}


def test_same_question_about_different_code_is_not_a_repeat():
    client = _Scripted({"problems": [_trace("print(1)", "1"), _trace("print(2)", "2"), _trace("print(1)", "1")]})
    kept = labs.write_problems("loops", {"name": "Loops"}, "", client, count=3)
    assert [p["code"] for p in kept] == ["print(1)", "print(2)"]


def test_sign_in_problem_reaches_the_student_unchanged():
    message = "Claude isn't signed in. Open the Claude app and sign in, then try again."
    for client in (_Scripted(RuntimeError(message)),
                   _Scripted({"title": "Loops", "topics": [{"name": "Loops"}]}, RuntimeError(message))):
        with pytest.raises(RuntimeError) as caught:
            labs.build_lab("loops", client)
        assert str(caught.value) == message


def test_a_percent_counts_as_the_same_decimal():
    step = labs.clean_step(number(ask="What is P(Z < 1.50)?", answers=["0.9332", ".9332"], calc="", unit=""))
    assert all(labs.check_step(step, given) for given in ("0.9332", ".9332", "93.32%", "93.32 %"))
    assert not any(labs.check_step(step, given) for given in ("93.32", "9.332%", "0.0668", "%"))
    in_percent = labs.clean_step(number(ask="What percent?", answers=["12"], calc="150/1250*100", unit="%"))
    assert labs.check_step(in_percent, "12%") and not labs.check_step(in_percent, "0.12")
    assert not labs.check_step(in_percent, "1200%")


def test_sign_in_button_starts_claudes_own_sign_in(monkeypatch):
    started = []
    monkeypatch.setattr(backend, "find_claude_executable", lambda: "claude")
    monkeypatch.setattr(backend.subprocess, "Popen", lambda cmd, **kw: started.append(cmd))
    assert app_module.app.test_client().post("/api/claude-login").json["ok"]
    assert started == [["claude", "auth", "login"]]
    monkeypatch.setattr(backend, "find_claude_executable", lambda: None)
    assert not app_module.app.test_client().post("/api/claude-login").json["ok"]


def _scores(prompt, answers=("84.13",), **last):
    return {"title": "Percentile", "prompt": prompt, "solution": ["Look it up."],
            "steps": [number(ask="z-score?", answers=["1"], calc="(78-70)/8", unit=""),
                      number(ask="Percent below?", answers=list(answers), calc="", unit="%", **last)]}


def test_same_numbers_in_a_new_sentence_is_a_repeat():
    first = "A student scored 78 on a test with a mean of 70 and a standard deviation of 8. What percent scored below?"
    again = "On a standardized test the mean is 70, the standard deviation is 8 and Ana got 78. What percent scored lower?"
    client = _Scripted({"problems": [_scores(first), _scores(again), _scores(again.replace("lower", "higher"), ["15.87"])]})
    kept = labs.write_problems("z", {"name": "z"}, "", client, count=3)
    assert [p["steps"][-1]["answers"][0] for p in kept] == ["84.13", "15.87"]
    assert labs.write_problems("z", {"name": "z"}, "", _Scripted({"problems": [_scores(again)]}), count=1, existing=kept) == []


def test_unfair_or_empty_steps_are_caught():
    two_right = choice(options=["Row 1.0", "Row 1.0 (left tail)", "Row 1.5"], answer="Row 1.0 (left tail)")
    assert labs.clean_step(two_right) is None
    assert labs.clean_step(choice(options=["Row 1 (left)", "Row 1 (right)"], answer="Row 1 (left)"))
    assert labs.clean_step(number(ask="Height, to the nearest whole number?", answers=["164.5"], calc="175-10.5")) is None
    assert labs.clean_step(number(ask="Height, to the nearest whole number?", answers=["165"], calc="", unit="cm"))
    echo = number(ask="Round to two places.", answers=["80.32"], calc="", unit="")
    kept = labs.clean_problem(problem(steps=[number(answers=["80.32"], calc="72+1.04*8", unit=""), echo]))
    assert len(kept["steps"]) == 1

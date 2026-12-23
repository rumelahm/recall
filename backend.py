import re
import uuid
import os
import json
import random
import base64
import glob
import shutil
import subprocess
import tempfile
import threading
import sys
from datetime import datetime

import local_model

# ---------------- Claude (via Claude Code, no API key) ----------------
# Every AI call in this app runs through the Claude Code command-line engine
# ("claude.exe"), which uses the Claude account you're signed into instead of
# a separate pay-per-use Anthropic API key. Each call starts claude.exe in
# one-shot print mode with all coding tools, MCP servers and project settings
# switched off, so it behaves like a plain question-and-answer model call.
#
# The rest of this file was written against the Anthropic SDK
# (client.messages.create(...) -> response.content[...]). _ClaudeCodeClient
# below copies that exact shape, so none of the ~20 call sites had to change.
# Images and PDFs are passed as the same base64 content blocks as before.
#
# The "api_key" parameters still threaded through many functions no longer
# hold a key: they carry the path to claude.exe (see get_api_key), and a
# falsy value still means "Claude isn't available".
#
# 180s timeout: without one a stuck call ties up one of Flask's worker
# threads forever and the app looks frozen (see desktop.py). Long notebook
# summaries can legitimately take a while, so it isn't set tighter.
CLAUDE_API_TIMEOUT_SECONDS = 180
CLAUDE_SYSTEM_PROMPT = (
    "You are the AI engine inside recall., a study app that turns a student's course "
    "materials and quizzes into flashcards, summaries and practice for their exams. "
    "Follow the user's instructions exactly, especially requested output formats such "
    "as JSON-only replies. Be accurate: the student is relying on this to pass exams."
)


NOT_SIGNED_IN = (
    "Claude isn't signed in yet. In Settings, click Sign in to Claude. "
    "It's separate from the Claude app's own sign-in, and you only do it once."
)


def find_claude_executable():
    """Locate claude.exe. Checked in order: RECALL_CLAUDE_PATH env var, a
    `claude` on PATH, the standalone installer's location, then the copy the
    Claude desktop app bundles (its folder name changes with every app
    update, so the newest one is picked rather than a fixed path)."""
    override = os.environ.get("RECALL_CLAUDE_PATH")
    if override and os.path.isfile(override):
        return override
    on_path = shutil.which("claude")
    if on_path:
        return on_path
    home = os.path.expanduser("~")
    local = os.environ.get("LOCALAPPDATA", os.path.join(home, "AppData", "Local"))
    candidates = [os.path.join(home, ".local", "bin", "claude.exe")]
    for pattern in (
        os.path.join(local, "Claude-Data", "*", "claude-code", "*", "*", "claude.exe"),
        os.path.join(local, "Claude*", "**", "claude-code", "*", "*", "claude.exe"),
        os.path.join(os.environ.get("APPDATA", ""), "Claude*", "**", "claude-code", "*", "*", "claude.exe"),
    ):
        candidates += sorted(glob.glob(pattern, recursive=True), key=os.path.getmtime, reverse=True)
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


class _Block:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _Response:
    def __init__(self, text, stop_reason):
        self.content = [_Block(text)] if text else []
        self.stop_reason = stop_reason


class _Messages:
    def __init__(self, exe):
        self._exe = exe

    def create(self, model=None, max_tokens=None, messages=None, **_ignored):
        # max_tokens is accepted for compatibility but not needed: Claude Code
        # manages output length itself, so answers no longer get cut short.
        content = (messages or [{}])[-1].get("content", "")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        payload = json.dumps({"type": "user", "message": {"role": "user", "content": content}})
        cmd = [
            self._exe, "-p",
            "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--model", model or get_model(),
            "--effort", "low",
            "--tools", "",
            "--system-prompt", CLAUDE_SYSTEM_PROMPT,
            "--strict-mcp-config", "--setting-sources", "",
            "--no-session-persistence", "--max-turns", "1",
        ]
        # Never let a stray API key in the environment take over from the
        # signed-in account - the whole point is not to use one.
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        try:
            proc = subprocess.run(
                cmd, input=payload, capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=tempfile.gettempdir(), env=env, timeout=CLAUDE_API_TIMEOUT_SECONDS,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError("Claude took too long to answer (over 3 minutes). Try again, or use a smaller file.")
        except OSError as e:
            raise RuntimeError(f"Couldn't start Claude ({e}). Make sure the Claude app is installed.")

        result = None
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "result":
                result = event

        if result is None:
            detail = (proc.stderr or proc.stdout or "").strip()[:300]
            raise RuntimeError(f"Claude didn't return an answer. {detail}".strip())
        if result.get("is_error"):
            msg = str(result.get("result") or result.get("subtype") or "unknown error")
            low = msg.lower()
            if "login" in low or "log in" in low or "auth" in low or result.get("api_error_status") in (401, 403):
                raise RuntimeError(NOT_SIGNED_IN)
            if "limit" in low or result.get("api_error_status") == 429:
                raise RuntimeError(f"You've hit your Claude usage limit for now: {msg}")
            raise RuntimeError(f"Claude returned an error: {msg}")
        return _Response(result.get("result") or "", result.get("stop_reason"))


class _ClaudeCodeClient:
    def __init__(self, exe):
        self.messages = _Messages(exe)


def using_local_model():
    return load_ui_settings()["provider"] == "ollama"


def _make_client(api_key=None):
    settings = load_ui_settings()
    if settings["provider"] == "ollama":
        return local_model.LocalClient(settings["local_model"], CLAUDE_SYSTEM_PROMPT)
    exe = api_key if api_key and os.path.isfile(str(api_key)) else find_claude_executable()
    if not exe:
        raise RuntimeError("Couldn't find Claude on this computer. Install the Claude app and sign in.")
    return _ClaudeCodeClient(exe)


def _response_text(response):
    """Safely pull the text out of a Claude API response. Every call site in
    this file used to do response.content[0].text directly, which throws an
    unhandled IndexError/AttributeError if content is ever empty (e.g. the
    response hit max_tokens before producing any text) - that unhandled
    exception then surfaces to the person as a raw Python error instead of
    a readable message. Raises ValueError with a clear message instead."""
    if not response.content:
        raise ValueError("Claude's response came back empty. Try again - this is usually a one-off API hiccup.")
    # Newer models can put a thinking block (or a tool block) before the answer,
    # so collect every text block rather than assuming the first block is text.
    parts = [blk.text for blk in response.content if getattr(blk, "type", "text") == "text" and hasattr(blk, "text")]
    if not parts:
        if getattr(response, "stop_reason", None) == "max_tokens":
            raise ValueError("Claude ran out of room before finishing its answer. Try again, or use a smaller file.")
        raise ValueError("Claude's response wasn't in the expected format. Try again.")
    return "".join(parts)


def get_persistent_dir():
    """Where config/data files live: next to the exe when packaged, or next to this script otherwise."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = get_persistent_dir()
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
DATA_PATH = os.path.join(BASE_DIR, "quiz_data.json")
SCREENSHOTS_DIR = os.path.join(os.path.expanduser("~"), "Pictures", "ScreenshotBot")

MASTERED_LEVEL = 3
APP_VERSION = "5.1"  # bump this with each future update so the sidebar always reflects the current build


def parse_claude_json(raw_text):
    """Parse a JSON object Claude was asked to return. Tries strict parsing
    first; if that fails, attempts two repair passes, in order:

    1. The most common LLM slip - an unescaped literal newline/tab/
    carriage-return left inside a JSON string value (this happens most
    often when the response embeds multi-line content like Python code as
    a string field, e.g. code practice's reference_solution). Walks the
    raw text tracking whether we're inside a string (toggled by unescaped
    double-quotes, with backslash-escapes tracked so an escaped quote
    doesn't wrongly toggle it) and escapes control characters only when
    inside a string, leaving the surrounding JSON structure intact.

    2. An unescaped literal double-quote INSIDE a string value (e.g. the
    model writes "the term "contradiction" means..." instead of properly
    escaping the inner quotes) - a real, observed failure especially on
    proof-heavy content that naturally quotes terms/definitions. This one
    can't be fixed by the generic walk above (an unescaped inner quote is
    indistinguishable from a real string boundary without knowing the
    intended JSON shape), so it's handled structurally instead: for a
    response that's a single top-level {"key": "value"} object (the shape
    every prompt in this codebase that hits this failure actually asks
    for), locates the value by its key, then re-escapes every double-quote
    strictly between that value's opening quote and the LAST double-quote
    in the text (which must be the value's real closing quote, since nothing
    can legally follow it but the closing "} of a single-field object) -
    anything in between is, by construction, inside the string, so it's
    safe to escape unconditionally rather than guessing quote-by-quote with
    no structural anchor.

    Raises json.JSONDecodeError if the text still isn't valid JSON after
    both repair attempts - these are targeted fixes for specific known
    failure modes, not a general-purpose JSON fixer."""
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    repaired = []
    in_string = False
    escape_next = False
    for ch in raw_text:
        if escape_next:
            repaired.append(ch)
            escape_next = False
            continue
        if ch == "\\":
            repaired.append(ch)
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            repaired.append(ch)
            continue
        if in_string and ch == "\n":
            repaired.append("\\n")
        elif in_string and ch == "\t":
            repaired.append("\\t")
        elif in_string and ch == "\r":
            repaired.append("\\r")
        else:
            repaired.append(ch)

    newline_repaired = "".join(repaired)
    try:
        return json.loads(newline_repaired)
    except json.JSONDecodeError:
        pass

    quote_repaired = _repair_unescaped_inner_quotes(raw_text)
    if quote_repaired is not None:
        try:
            return json.loads(quote_repaired)
        except json.JSONDecodeError:
            pass

    # Both repair strategies failed - raise a real JSONDecodeError (from the
    # newline-repair attempt, since that's the more informative of the two
    # failure modes to report) rather than silently returning something.
    return json.loads(newline_repaired)


def _repair_unescaped_inner_quotes(raw_text):
    """Structural repair for a single-top-level-field JSON object (e.g.
    {"summary_markdown": "..."}) whose string value contains unescaped
    inner double-quotes. Returns a repaired JSON string, or None if
    raw_text doesn't match the expected {"key": "...anything...} shape
    this repair knows how to handle (so the caller falls through to
    raising the original error rather than this function guessing wrong
    on a shape it wasn't built for).

    Strategy: find the FIRST '"key": "' pattern (the only field name/open
    quote this codebase's single-field prompts ever produce), then treat
    EVERYTHING between that value's opening quote and the LAST double-quote
    in the entire text as the string's content - the last quote in a
    single-field object's raw text must be the value's real closing quote,
    since nothing can legally follow it but whitespace and the closing "}".
    Every quote strictly in between is therefore an inner quote, by
    construction, and safe to escape unconditionally (existing backslash-
    escaped quotes are left alone, so this doesn't double-escape a quote
    the model already handled correctly)."""
    import re as _re
    m = _re.search(r'\{\s*"(\w+)"\s*:\s*"', raw_text)
    if not m:
        return None
    value_start = m.end()
    last_quote = raw_text.rfind('"')
    if last_quote <= value_start:
        return None

    prefix = raw_text[:value_start]
    body = raw_text[value_start:last_quote]
    suffix = raw_text[last_quote:]

    fixed_body = []
    escape_next = False
    for ch in body:
        if escape_next:
            fixed_body.append(ch)
            escape_next = False
            continue
        if ch == "\\":
            fixed_body.append(ch)
            escape_next = True
            continue
        if ch == '"':
            fixed_body.append('\\"')
        else:
            fixed_body.append(ch)

    return prefix + "".join(fixed_body) + suffix


# ---------------- Claude availability ----------------
# Replaces the old saved API key. Kept under the old name because ~40 call
# sites use it as their "is AI available?" check; it now returns the path to
# claude.exe, or None if Claude isn't installed.

def get_api_key():
    # Only ever checked for "is an AI available?" - _make_client picks which one.
    return "ollama" if using_local_model() else find_claude_executable()


get_claude = get_api_key


# ---------------- UI settings (theme, accent, corners) ----------------
# Stored in its own settings.json next to config.json/quiz_data.json rather
# than in the browser's localStorage: the desktop window runs in a private
# webview session, so anything kept only in localStorage is forgotten every
# time the app closes.

SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")
ALLOWED_THEMES = ("matte", "obsidian", "midnight", "paper")
ALLOWED_CORNERS = ("sharp", "default", "round")
ALLOWED_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5")
DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_UI_SETTINGS = {"theme": "matte", "accent": None, "corners": "default", "model": DEFAULT_MODEL,
                       "provider": "claude", "local_model": None}


def clean_ui_settings(raw):
    """Keep only known keys with valid values; anything else falls back to the default."""
    import re as _re
    raw = raw if isinstance(raw, dict) else {}
    cleaned = dict(DEFAULT_UI_SETTINGS)
    if raw.get("theme") in ALLOWED_THEMES:
        cleaned["theme"] = raw["theme"]
    accent = raw.get("accent")
    if isinstance(accent, str) and _re.fullmatch(r"#[0-9a-fA-F]{6}", accent):
        cleaned["accent"] = accent.upper()
    if raw.get("corners") in ALLOWED_CORNERS:
        cleaned["corners"] = raw["corners"]
    if raw.get("model") in ALLOWED_MODELS:
        cleaned["model"] = raw["model"]
    if raw.get("provider") in ("claude", "ollama"):
        cleaned["provider"] = raw["provider"]
    if isinstance(raw.get("local_model"), str) and _re.fullmatch(r"[\w.:/-]{1,200}", raw["local_model"]):
        cleaned["local_model"] = raw["local_model"]
    return cleaned


def get_model():
    """The Claude model used for every request, chosen in Settings."""
    return load_ui_settings().get("model", DEFAULT_MODEL)


def load_ui_settings():
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r") as f:
                return clean_ui_settings(json.load(f))
        except (ValueError, OSError):
            pass
    return dict(DEFAULT_UI_SETTINGS)


def save_ui_settings(raw):
    cleaned = clean_ui_settings(raw)
    with open(SETTINGS_PATH, "w") as f:
        json.dump(cleaned, f)
    return cleaned


def start_claude_login():
    """Open Claude's own sign-in in a separate window. It opens the browser, and
    recall. never sees the password or code. Returns (ok, message)."""
    exe = find_claude_executable()
    if not exe:
        return False, "Couldn't find Claude on this computer. Install the Claude app first."
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    try:
        # a window of its own on Windows, because sign-in may ask for a code to be pasted
        subprocess.Popen([exe, "auth", "login"], env=env, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
    except OSError as e:
        return False, f"Couldn't start Claude ({e})."
    return True, "Finish signing in using your browser, then click Test connection."


def check_claude_connection():
    """Send one tiny real prompt to confirm Claude (or the local model) is
    answering. Only runs when the person clicks "Test connection" in Settings.
    Returns (ok, message)."""
    try:
        _make_client().messages.create(model=get_model(), messages=[{"role": "user", "content": "Reply with: ok"}])
        return True, None
    except Exception as e:
        return False, str(e)


# ---------------- Data storage ----------------

UNCATEGORIZED_ID = "uncategorized"


# Flask answers requests on several threads, so reads and writes take turns:
# otherwise one request could read the file while another is halfway through it.
_DATA_LOCK = threading.RLock()


def load_quiz_data():
    with _DATA_LOCK:
        return _load_quiz_data()


def _load_quiz_data():
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r") as f:
            data = json.load(f)
        changed_q = _backfill_question_fields(data)
        changed_c = _backfill_course_fields(data)
        changed_m = _backfill_material_fields(data)
        changed_w = _backfill_walkthrough_fields(data)
        if changed_q or changed_c or changed_m or changed_w:
            save_quiz_data(data)
        return data
    return {"sets": {}, "processed_files": [], "courses": {}, "materials": {}, "walkthroughs": {}}


def _backfill_walkthrough_fields(data):
    """Ensure the top-level 'walkthroughs' dict exists for data saved before
    guided walkthrough mode was added, and that every individual walkthrough
    dict has the fields added after the original design (retry-variant
    attempt tracking, hint tracking, completion timestamp) - so a
    walkthrough saved by an earlier build of this feature doesn't end up
    silently missing keys that get_active_guided_step/
    advance_walkthrough_step/etc. all assume exist. Returns True if changed."""
    changed = False
    if "walkthroughs" not in data:
        data["walkthroughs"] = {}
        return True
    for walkthrough_list in data["walkthroughs"].values():
        for w in walkthrough_list:
            if "step_attempts" not in w:
                w["step_attempts"] = {}
                changed = True
            if "check_attempts" not in w:
                w["check_attempts"] = 0
                changed = True
            if "hints_used_steps" not in w:
                w["hints_used_steps"] = []
                changed = True
            if "skipped_steps" not in w:
                w["skipped_steps"] = []
                changed = True
            if "completed_at" not in w:
                w["completed_at"] = None
                changed = True
            for step in w.get("guided_steps", []):
                if "retry_variants" not in step:
                    step["retry_variants"] = []
                    changed = True
            check_question = w.get("check_question")
            if check_question is not None and "retry_variants" not in check_question:
                check_question["retry_variants"] = []
                changed = True
    return changed


def _backfill_material_fields(data):
    """Ensure the top-level 'materials' dict exists for data saved before the
    summarize-then-flashcard pipeline was added, and that every material has
    a 'sections' list for data saved before per-section summarization was
    added. A material with no stored sections is assumed single-section
    (its whole summary treated as one topic named after its title) - this
    matches how a pre-sections material was actually generated (one
    unsectioned pass), so it isn't retroactively mis-split.
    Returns True if changed."""
    changed = False
    if "materials" not in data:
        data["materials"] = {}
        return True
    for material in data["materials"].values():
        if "sections" not in material or not material["sections"]:
            material["sections"] = [material.get("title", "Untitled material")]
            changed = True
    return changed


def _backfill_question_fields(data):
    """Bring questions saved by older versions up to the current schema:
    - assign a stable id if missing
    - infer 'attempted' if missing (best guess: any mastery > 0 must have been attempted at
      least once; a question sitting at 0 with no attempted flag is treated as not studied,
      since we can't distinguish 'never touched' from 'answered wrong and reset' after the fact)
    - convert legacy 'written' questions to 'multiple_choice'. Choices are left empty so
      ensure_choices_exist() lazily generates distractors the first time it's studied,
      the same path already used for any multiple_choice question missing choices.
    - ensure 'correct_answers' exists (used by multi_select questions)
    Returns True if any changes were made, so the caller can persist them."""
    import uuid as _uuid
    changed = False
    for set_data in data.get("sets", {}).values():
        for q in set_data.get("questions", []):
            if not q.get("id"):
                q["id"] = str(_uuid.uuid4())
                changed = True
            if "attempted" not in q:
                q["attempted"] = q.get("mastery", 0) > 0
                changed = True
            if q.get("question_type") == "written":
                q["question_type"] = "multiple_choice"
                q["choices"] = []
                q.pop("generated_choices", None)
                changed = True
            if "correct_answers" not in q:
                q["correct_answers"] = []
                changed = True
            if "source_section" not in q:
                # Questions saved before per-section flashcard generation
                # existed have no way to know which section they came from -
                # None is the honest answer (not a guess), and the module
                # list correctly treats None as "not attributable to any
                # one section" rather than mis-attributing it to section 1.
                q["source_section"] = None
                changed = True
    return changed


def _backfill_course_fields(data):
    """Bring data saved before course folders existed up to the current schema:
    - ensure a top-level 'courses' dict exists
    - any set missing a 'course' field (i.e. created before folders existed) is
      assigned to the standing 'Uncategorized' bucket, which is created on demand
      rather than always, so a fresh install with no legacy sets doesn't get a
      pointless empty folder.
    Returns True if any changes were made, so the caller can persist them."""
    changed = False
    if "courses" not in data:
        data["courses"] = {}
        changed = True

    needs_uncategorized = False
    for set_data in data.get("sets", {}).values():
        if "course" not in set_data:
            set_data["course"] = UNCATEGORIZED_ID
            needs_uncategorized = True
            changed = True

    if needs_uncategorized and UNCATEGORIZED_ID not in data["courses"]:
        data["courses"][UNCATEGORIZED_ID] = {"name": "Uncategorized"}
        changed = True

    return changed


def save_quiz_data(data):
    """Write to a temporary file, then swap it in, so a crash mid-save can't
    leave a half-written file in place of someone's cards."""
    with _DATA_LOCK:
        tmp = DATA_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, DATA_PATH)


def normalize_answer(text):
    return text.strip().lower().rstrip(".").strip()


def answers_match_set(given_list, correct_list):
    """Compare two lists of answer strings as sets, ignoring order/case/whitespace differences."""
    given_norm = {normalize_answer(a) for a in given_list}
    correct_norm = {normalize_answer(a) for a in correct_list}
    return given_norm == correct_norm


# ---------------- Answer/choice consistency ----------------

def snap_to_choice(answer, choices, min_ratio=0.6):
    """Return the entry in choices that the stated answer actually refers
    to. Fixes a real, observed bug: the model generated a choice reading
    "...or interference with their business relationships" but stated the
    correct answer as "...or interfering with their business
    relationships" - one word different, so exact-match grading marked the
    right pick WRONG while the feedback banner showed essentially the same
    text as the answer. Exact (normalized) match wins first; otherwise the
    closest choice by similarity is used if it's close enough to be the
    same answer reworded. Returns None if nothing is close enough - the
    caller decides whether that means "drop this question" (generation
    time) or "fall back to the stored text" (grading time)."""
    if not answer or not choices:
        return None
    norm_answer = normalize_answer(str(answer))
    for c in choices:
        if normalize_answer(str(c)) == norm_answer:
            return c
    import difflib
    best, best_ratio = None, 0.0
    for c in choices:
        ratio = difflib.SequenceMatcher(None, norm_answer, normalize_answer(str(c))).ratio()
        if ratio > best_ratio:
            best, best_ratio = c, ratio
    return best if best_ratio >= min_ratio else None


def resolve_mc_correct_answer(question):
    """Grading-time guard for questions ALREADY saved with the mismatch
    above - maps the stored correct_answer onto whichever displayed choice
    it actually refers to, so a correct click is graded correct without
    needing to regenerate the set. Falls back to the stored text unchanged
    if no choice is a close enough match."""
    correct = question.get("correct_answer")
    choices = question.get("choices") or question.get("generated_choices") or []
    snapped = snap_to_choice(correct, choices)
    return snapped if snapped is not None else correct


# ---------------- Fill in the blank ----------------
# A fill_in_blank question stores its sentence in "question" with each blank
# written as three or more underscores, and "blanks" as an ordered list of
# {"answers": [accepted forms...]} - one entry per blank, in order. Grading
# is deterministic (normalized comparison against the accepted forms), same
# principle as every other question type here: never ask the model at
# grading time whether something "looks right".

def _blank_marker_re():
    import re as _re
    return _re.compile(r"_{3,}")


def count_blanks(text):
    return len(_blank_marker_re().findall(text or ""))


def number_blanks(text):
    """"Have: n = ___ ... Want: ___" -> "Have: n = __(1)__ ... Want: __(2)__"
    so the numbered answer boxes under the question line up visibly with
    the blanks in the sentence."""
    counter = {"n": 0}
    def _repl(m):
        counter["n"] += 1
        return f"__({counter['n']})__"
    return _blank_marker_re().sub(_repl, text or "")


def normalize_blanks(raw_blanks):
    """Accept the shapes a generation call (or the review screen) might
    produce - [{"answers": [...]}, ...], [["a", "b"], ...], or ["a", ...] -
    and return the canonical [{"answers": [str, ...]}, ...] form, dropping
    empty strings so an accidental blank line never becomes an accepted
    answer."""
    result = []
    for b in raw_blanks or []:
        if isinstance(b, dict):
            answers = b.get("answers") or ([b["answer"]] if b.get("answer") else [])
        elif isinstance(b, (list, tuple)):
            answers = list(b)
        else:
            answers = [b]
        answers = [str(a).strip() for a in answers if str(a).strip()]
        result.append({"answers": answers})
    return result


_BLANK_FILLER_WORDS = {
    "is", "are", "was", "were", "be", "being", "been",
    "not", "always", "never", "sometimes", "only", "just",
    "the", "a", "an", "this", "that", "these", "those",
    "and", "or", "but", "so", "if", "then", "of", "to", "in", "on", "at",
    "it", "its", "which", "when", "where", "also", "still", "must", "can",
}


def has_only_filler_answers(blanks):
    """Catches a real, observed generation failure: a blank whose ONLY
    accepted answer is a bare grammatical filler word ("is", "always",
    "not") rather than the actual content being tested - e.g. a sentence
    like "The empty set ___ a subset of every set" where the blank should
    test a real fact/term but the model instead filled it with connective
    glue, producing an answer that reads as nonsense once substituted back
    in ("(1) is (2) always"). This can't catch every incoherent answer
    (that needs real language understanding this check doesn't have), but
    it reliably catches this specific, observed failure shape: every
    single accepted form for a blank being nothing but a stopword. A blank
    with EVEN ONE non-filler accepted answer (e.g. ["is", "is a subset"])
    passes - the check only fires when NOTHING substantive was offered."""
    for b in blanks:
        if not b["answers"]:
            continue
        if all(a.strip().lower() in _BLANK_FILLER_WORDS for a in b["answers"]):
            return True
    return False


def _normalize_blank_answer(text):
    """Normalization for a single blank: case/whitespace-insensitive, plus
    treating the common typed stand-ins for logic/math symbols as the same
    thing, since nobody types ∀ or → on a keyboard during practice -
    "~p", "¬p" and "not p"-style variants the model lists as alternates all
    land on the same canonical form. Leading articles are dropped so "the
    contrapositive" and "contrapositive" match."""
    s = str(text or "").strip().lower()

    # Unicode superscript sequences (exponents) -> "^..." ASCII form, e.g.
    # "x⁻¹" -> "x^-1", "n²" -> "n^2", "a⁽²⁾" -> "a^(2)" - a real, observed
    # gap: only ² and ³ were individually mapped below, so a stored answer
    # like "x⁻¹" (superscript minus + superscript one, two separate
    # characters) never matched typed "x^-1" even though they're the same
    # value. Handles every digit and a leading superscript minus/plus as
    # one contiguous run, not just the two most common bare exponents.
    import re as _re
    _superscript_map = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾", "0123456789-+()")
    def _convert_superscript_run(m):
        return "^" + m.group(0).translate(_superscript_map)
    s = _re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾]+", _convert_superscript_run, s)

    replacements = [
        ("↔", "<->"), ("⇔", "<->"), ("<=>", "<->"),
        ("→", "->"), ("⇒", "->"), ("=>", "->"),
        ("¬", "~"), ("∧", "^"), ("∨", " v "),
        ("≥", ">="), ("≤", "<="), ("≠", "!="),
        ("·", "*"), ("×", "*"),
        ("∀", "forall "), ("∃", "exists "),
        ("∈", " in "), ("∉", " notin "),
        ("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'"),
    ]
    for a, b in replacements:
        s = s.replace(a, b)

    # Square root: "√n", "sqrt(n)", "sqrt n", and "sqrt{n}" all mean the
    # same thing, but none of these forms matched each other before - a
    # real, observed gap (nobody has a √ key on a keyboard, so a stored
    # "√n" answer was only ever typeable by copy-pasting the exact
    # character). Canonicalize every form to "sqrt(...)" - the word form,
    # since that's what's actually typeable. "√n" -> "sqrt(n)"; "√(a+b)"
    # -> "sqrt(a+b)" (already has its own parens, don't double them);
    # "sqrt n" / "sqrt{n}" -> "sqrt(n)".
    s = _re.sub(r"√\(([^()]*)\)", r"sqrt(\1)", s)          # √(...) -> sqrt(...)
    s = _re.sub(r"√([a-z0-9]+)", r"sqrt(\1)", s)            # √n, √2n -> sqrt(n), sqrt(2n)
    s = _re.sub(r"sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)     # sqrt{n} -> sqrt(n)
    s = _re.sub(r"sqrt\s+([a-z0-9]+)\b", r"sqrt(\1)", s)    # sqrt n -> sqrt(n) (only when not already followed by "(")

    # Normalize every ^-prefixed exponent form to one canonical shape so
    # "x^-1", "x^(-1)", and (after the superscript conversion above)
    # "x⁻¹" all end up identical: strip optional parens/braces right after
    # a caret, e.g. "x^(-1)" and "x^{-1}" -> "x^-1".
    s = _re.sub(r"\^[({]\s*(-?\d+)\s*[)}]", r"^\1", s)
    # Word forms of the same connectives/quantifiers, applied to BOTH the
    # typed answer and every accepted answer, so "not p" matches "~p" and
    # "there exists x in D such that not P(x)" matches "∃x ∈ D, ~P(x)"
    # even when the model only listed the symbol form as accepted. Because
    # both sides are rewritten identically, this can only merge genuinely
    # equivalent notations - it can't make two different answers equal.
    word_forms = [
        (r"\bif and only if\b", "<->"), (r"\biff\b", "<->"),
        (r"\bimplies\b", "->"),
        (r"\bfor (all|every|each)\b", "forall"),
        (r"\bthere (exists|exist)\b", "exists"), (r"\bthere is (a|an|some)\b", "exists"),
        (r"\bsuch that\b", ","),
        (r"\bnot\s+", "~"), (r"\band\b", "^"), (r"\bor\b", " v "),
    ]
    for pattern, repl in word_forms:
        s = _re.sub(pattern, repl, s)

    # Strip REDUNDANT parentheses around a pure product/single term - e.g.
    # "(ad)/(bc)" and "ad/(bc)" are the same value (grouping parens around
    # a bare product don't change anything), so normalize away parens that
    # wrap content with no "+" or "-" inside them (only letters, digits,
    # "*", "^", "." - i.e. genuinely just multiplication/exponentiation,
    # never addition or subtraction, where removing parens WOULD change
    # the value, e.g. "(a+d)/(bc)" must NOT become "a+d/(bc)" - those are
    # different expressions under order of operations). Applied repeatedly
    # since one strip can expose another pair to strip (e.g. "((ad))").
    for _ in range(3):
        new_s = _re.sub(r"\(([a-z0-9*.^]+)\)", r"\1", s)
        if new_s == s:
            break
        s = new_s

    s = s.strip(" .\"'")
    for article in ("the ", "a ", "an "):
        if s.startswith(article):
            s = s[len(article):]
            break
    return "".join(s.split())



# ---------------- Counting expressions ----------------
# Lets a fill-in-the-blank answer like "26*25*24", "P(26,3)", "5 choose 2"
# or "15,600" match any other form of the same whole number. Only digits,
# + - * / ^ ( ) ! and c(), p() calls are evaluated, nothing else.

def _eval_count_expr(text):
    import re as _re, ast as _ast
    from fractions import Fraction
    from math import comb as _comb, perm as _perm, factorial as _fact
    s = str(text or "").strip().lower()
    if not s or not any(ch.isdigit() for ch in s) or len(s) > 80:
        return None
    s = s.replace("\u00b7", "*").replace("\u00d7", "*").replace("\u2212", "-").replace("\u2217", "*")
    s = _re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(])", "*", s)
    s = _re.sub(r"\^", "**", s)
    if not _re.search(r"[cp]\s*\(", s):
        s = _re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = _re.sub(r"\(?\s*(\d+)\s*choose\s*(\d+)\s*\)?", r"c(\1,\2)", s)
    s = _re.sub(r"(?<![a-z])(\d+)\s*c\s*(\d+)(?![\d(])", r"c(\1,\2)", s)
    s = _re.sub(r"(?<![a-z])(\d+)\s*p\s*(\d+)(?![\d(])", r"p(\1,\2)", s)
    s = _re.sub(r"(\d+)\s*!", r"fact(\1)", s)
    s = _re.sub(r"\)\s*!", ")!", s)
    if "!" in s or not _re.fullmatch(r"[0-9a-z_+\-*/(), .]*", s):
        return None
    try:
        tree = _ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def ev(node):
        if isinstance(node, _ast.Expression):
            return ev(node.body)
        if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, _ast.UnaryOp) and isinstance(node.op, (_ast.USub, _ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, _ast.USub) else v
        if isinstance(node, _ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, _ast.Add): return a + b
            if isinstance(node.op, _ast.Sub): return a - b
            if isinstance(node.op, _ast.Mult): return a * b
            if isinstance(node.op, _ast.Div):
                if b == 0: raise ValueError
                return a / b
            if isinstance(node.op, _ast.Pow):
                if b.denominator != 1 or abs(b) > 400 or abs(a) > 10 ** 6:
                    raise ValueError
                return a ** int(b)
            raise ValueError
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and not node.keywords:
            args = [ev(x) for x in node.args]
            if any(x.denominator != 1 or x < 0 or x > 1000 for x in args):
                raise ValueError
            args = [int(x) for x in args]
            if node.func.id == "fact" and len(args) == 1:
                return Fraction(_fact(args[0]))
            if node.func.id == "c" and len(args) == 2:
                return Fraction(_comb(*args))
            if node.func.id == "p" and len(args) == 2:
                return Fraction(_perm(*args))
        raise ValueError

    try:
        return ev(tree)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None


def check_fill_in_blank(given_list, blanks):
    """Grade every blank independently. Returns (all_correct, per_blank
    results list of bools, display string of the expected answers). A blank
    also counts as correct if both sides parse as the same number (so
    "0.50" matches "1/2"), reusing the walkthrough numeric matcher."""
    blanks = normalize_blanks(blanks)
    given_list = list(given_list or [])
    results = []
    for i, blank in enumerate(blanks):
        given = given_list[i] if i < len(given_list) else ""
        norm_given = _normalize_blank_answer(given)
        ok = False
        if norm_given:
            for accepted in blank["answers"]:
                if norm_given == _normalize_blank_answer(accepted):
                    ok = True
                    break
                applicable, numeric_ok = _try_numeric_match(accepted, given)
                if applicable and numeric_ok:
                    ok = True
                    break
                g_val, a_val = _eval_count_expr(given), _eval_count_expr(accepted)
                if g_val is not None and a_val is not None and g_val == a_val:
                    ok = True
                    break
        results.append(ok)
    all_correct = bool(blanks) and all(results)
    return all_correct, results, fill_in_blank_answer_display(blanks)


def fill_in_blank_answer_display(blanks):
    blanks = normalize_blanks(blanks)
    parts = []
    for i, b in enumerate(blanks, start=1):
        parts.append(f"({i}) {b['answers'][0] if b['answers'] else '?'}")
    return "  ".join(parts)


# ---------------- Term coverage ----------------

def extract_key_terms(summary_markdown):
    """Pull the "Important Terms" out of a material's summary, grouped by
    section. Handles both formats the summarizer has produced: a markdown
    table ("| **Term** | definition |") and bullets ("- **Term**: ..."). Returns
    [{"section": title-or-None, "terms": [term, ...]}, ...]. Parenthetical
    symbol notes are dropped from the term ("Subset ($A \\subseteq B$)" ->
    "Subset") so it can be matched against plain question text."""
    import re as _re
    groups = []
    for section_title, body in _split_summary_into_sections(summary_markdown):
        i = body.find("Important Terms")
        if i < 0:
            continue
        rest = body[i + len("Important Terms"):]
        # Stop at the next "##" heading so terms from a later heading
        # (Worked Examples, How It Connects) aren't picked up.
        j = rest.find("\n## ")
        block = rest if j < 0 else rest[:j]
        terms = []
        for m in _re.finditer(r"\*\*([^*\n]{2,80}?)\*\*", block):
            raw = m.group(1).strip().rstrip(":").strip()
            raw = raw.split("(")[0].strip(" )$\\")
            # Skip symbol-only entries (e.g. a row that lists ℕ, ℤ, ℚ, ℝ) -
            # there's no word to look for in a question.
            if len(_re.findall(r"[A-Za-z]", raw)) < 3:
                continue
            if raw and raw.lower() not in [t.lower() for t in terms]:
                terms.append(raw)
        if terms:
            groups.append({"section": section_title, "terms": terms})
    return groups


def _term_variants(term):
    """Forms of a term that count as "mentioned": the term itself, each side
    of "A/B" and "A (B)" style terms, and simple singular/plural."""
    import re as _re
    variants = set()
    for part in _re.split(r"\s*/\s*|\s+or\s+", term.lower()):
        part = part.strip()
        if len(part) < 2:
            continue
        variants.add(part)
        if part.endswith("s") and len(part) > 3:
            variants.add(part[:-1])
        else:
            variants.add(part + "s")
    return variants


def _question_search_text(q):
    parts = [q.get("question", ""), q.get("correct_answer") or ""]
    parts += list(q.get("choices") or [])
    parts += list(q.get("correct_answers") or [])
    for b in q.get("blanks") or []:
        parts += list(b.get("answers") or [])
    for pair in q.get("pairs") or []:
        parts += [str(x) for x in (pair if isinstance(pair, (list, tuple)) else [pair])]
    return " ".join(str(x) for x in parts).lower()


def term_coverage(data, material_id):
    """Which of a material's key terms does its flashcard set actually test?
    A term counts as covered if it (or a plural/alternate form) appears in any
    question's text, choices, or answers. Returns None if the material has no
    linked set yet, else {"total", "covered", "missing_by_section": [...]}.
    This is a text-match check, not a judgment of question QUALITY - a term
    that only appears as a wrong-answer choice still counts as mentioned - so
    treat "covered" as "at least appears", and "missing" as a reliable gap."""
    import re as _re
    material = data["materials"].get(material_id)
    if not material or not material.get("linked_set_name"):
        return None
    questions = data["sets"].get(material["linked_set_name"], {}).get("questions", [])
    haystack = " ".join(_question_search_text(q) for q in questions)
    haystack = _re.sub(r"\s+", " ", haystack)

    total, covered, missing_by_section = 0, 0, []
    for group in extract_key_terms(material.get("summary_markdown", "")):
        missing = []
        for term in group["terms"]:
            total += 1
            if any(_re.search(r"(?<![a-z])" + _re.escape(v) + r"(?![a-z])", haystack) for v in _term_variants(term)):
                covered += 1
            else:
                missing.append(term)
        if missing:
            missing_by_section.append({"section": group["section"], "terms": missing})
    return {"total": total, "covered": covered, "missing_by_section": missing_by_section,
            "question_count": len(questions)}


# ---------------- Subject detection ----------------

_DISCRETE_MATH_SIGNALS = [
    "contrapositive", "contradiction", "counterexample", "quantifier",
    "truth table", "tautology", "predicate", "modus ponens", "modus tollens",
    "logical equivalence", "logically equivalent", "generic particular",
    "proof by", "biconditional", "conditional statement", "vacuously",
    "universal statement", "existential statement", "de morgan",
    "∀", "∃", "↔", "¬",
    # Set theory / notation (Epps 1.1-1.2 style content has little proof
    # vocabulary but is squarely discrete math)
    "set-builder", "set builder", "set-roster", "set roster", "subset",
    "cartesian product", "ordered pair", "empty set", "∈", "⊆", "∅",
]


def looks_like_discrete_math(text):
    """Free, deterministic check (no API call) for whether a material is
    logic/proof content, used to PRE-CHECK the "include discrete math
    questions" box when generating flashcards - the box stays visible and
    uncheckable, so a false positive costs one click, not a wrong set.
    Requires several DISTINCT signals, not one stray word, so a business or
    architecture material that happens to say "contradiction" once doesn't
    trip it."""
    lowered = (text or "").lower()
    hits = sum(1 for signal in _DISCRETE_MATH_SIGNALS if signal in lowered)
    return hits >= 3


def normalize_set_name(name):
    """Strip punctuation/casing differences so 'Lab 2F:' and 'Lab 2F.' compare as equal."""
    import re
    cleaned = re.sub(r'[^\w\s]', '', name.lower())
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def find_similar_set_name(new_name, existing_set_names):
    """Return an existing set name that closely matches new_name (ignoring punctuation/case), or None."""
    normalized_new = normalize_set_name(new_name)
    for existing_name in existing_set_names:
        if normalize_set_name(existing_name) == normalized_new and existing_name != new_name:
            return existing_name
    return None


def normalize_question_text(text):
    """Normalize question text for duplicate comparison - lowercase, strip whitespace/punctuation."""
    import re
    cleaned = re.sub(r'[^\w\s]', '', (text or "").lower())
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def find_duplicate_questions(questions):
    """Return a list of (index_a, index_b) pairs where questions[index_a] and questions[index_b]
    have near-identical question text. Only the first match per question is reported."""
    seen = {}
    duplicates = []
    for i, q in enumerate(questions):
        normalized = normalize_question_text(q.get("question", ""))
        if not normalized:
            continue
        if normalized in seen:
            duplicates.append((seen[normalized], i))
        else:
            seen[normalized] = i
    return duplicates


def find_cross_set_duplicates(questions_a, questions_b):
    """Return list of (index_in_a, index_in_b) pairs that look like the same question,
    for previewing a merge between two sets before it happens."""
    normalized_a = {normalize_question_text(q.get("question", "")): i for i, q in enumerate(questions_a)}
    matches = []
    for j, q in enumerate(questions_b):
        normalized = normalize_question_text(q.get("question", ""))
        if normalized and normalized in normalized_a:
            matches.append((normalized_a[normalized], j))
    return matches


# ---------------- Claude extraction ----------------

def extract_quiz_from_image(image_path, api_key):
    client = _make_client(api_key)

    with open(image_path, "rb") as f:
        image_data = base64.standard_b64encode(f.read()).decode("utf-8")

    ext = os.path.splitext(image_path)[1].lower()
    media_type = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(ext, "image/jpeg")

    prompt = """Look at this quiz screenshot. Extract the following:

1. The lab/quiz/assignment name if visible anywhere in the image (in a title bar, header, breadcrumb, or navigation area). If truly not visible, use "Unsorted".
2. The question text (the overall instruction, e.g. "Match each measurement with its equivalent answer").
3. The question TYPE, based on what's actually shown in the screenshot:
   - "true_false" if the only options are True/False (or Yes/No)
   - "matching" if there are two columns/lists of items that need to be paired together (e.g. numbered prompts matched to lettered or listed answers)
   - "multi_select" if the question says "select all that apply", "check all correct answers", or otherwise expects MORE THAN ONE correct choice to be picked from a list of options
   - "multiple_choice" for everything else with 3+ answer choices and exactly ONE correct answer
4. For "matching" questions: extract "pairs" as a list of {"prompt": "...", "answer": "..."} objects representing each CORRECT pairing shown in the screenshot (use any visible checkmarks/highlights/numbers to determine correct pairs). Leave "choices", "correct_answer", and "correct_answers" as empty/null for matching questions.
5. For "multi_select" questions: extract "choices" as the full list of individual selectable options (do NOT combine multiple correct options into one choice string), and "correct_answers" as a list of the exact text of EACH correct choice (marked by checkmarks, highlights, or color). Leave "correct_answer" null.
6. For "multiple_choice" and "true_false" questions: all answer choices, and "correct_answer" as the exact text of the single correct choice (marked with a checkmark, highlight, or color; null if not visible). Leave "correct_answers" as an empty list.

IMPORTANT - questions that fundamentally depend on IMAGES (not just text) as the answer choices, such as:
   - Dragging a sequence of unlabeled diagram/photo images into the correct order (e.g. stages of a process shown only as pictures)
   - Clicking/labeling a part of a diagram or photo
   - Selecting the correct image out of several similar images
These cannot be reproduced as clickable choices since only text is stored. Instead of skipping these or producing a broken question, CONVERT them into an equivalent "matching" question using your own accurate description of what each image depicts:
   - Look closely at each image and identify what stage/part/concept it actually shows (use labels already visible in the screenshot - like "Prophase I", "Metaphase I" - plus your own description of the distinguishing visual detail in each, e.g. "chromosomes aligned at the center" vs "chromosomes separating toward opposite poles").
   - Build "pairs" where the prompt is the stage/part name (in correct sequence order if it's a sequencing question) and the answer is a short, distinguishing description of what that image shows, so the person can study the concept without needing to see the original picture.
   - Set "question_type" to "matching" and rewrite the "question" text to reflect this (e.g. "Match each stage of meiosis I to what occurs during that stage").
   - Only do this conversion when the images are truly essential to answering (i.e. the choices have no other identifying text). If the images are just decorative alongside clearly readable text choices, extract normally per the rules above.

Respond ONLY with valid JSON in this exact format, nothing else:
{
  "set_name": "the lab or quiz name",
  "question": "the question text",
  "question_type": "multiple_choice" or "true_false" or "multi_select" or "matching",
  "choices": ["choice A", "choice B", "choice C", "choice D"],
  "correct_answer": "the exact text of the correct choice, or null",
  "correct_answers": ["choice B", "choice D"],
  "pairs": [{"prompt": "...", "answer": "..."}]
}"""

    response = client.messages.create(
        model=get_model(),
        max_tokens=1000,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )

    raw_text = _response_text(response).strip()
    raw_text = raw_text.replace("```json", "").replace("```", "").strip()

    return json.loads(raw_text)


def generate_distractors(question_text, correct_answer, api_key):
    if not api_key:
        return ["Wrong answer 1", "Wrong answer 2", "Wrong answer 3"]

    client = _make_client(api_key)

    prompt = f"""Question: {question_text}
Correct answer: {correct_answer}

Generate exactly 3 plausible but INCORRECT answer choices for this question, the SAME LENGTH, shape and level of detail as the correct answer (the correct answer must not stand out by being longer or more specific), and each one something a half-prepared student could believe. Respond ONLY with valid JSON: {{"distractors": ["wrong1", "wrong2", "wrong3"]}}"""

    try:
        response = client.messages.create(
            model=get_model(),
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
        return parse_claude_json(raw)["distractors"]
    except Exception:
        return ["Wrong answer 1", "Wrong answer 2", "Wrong answer 3"]


def generate_distractors_batch(items, api_key):
    """items: list of {"question": ..., "correct_answer": ...}. Returns a list of choice-lists
    (each correct answer + 3 generated distractors, shuffled) in the same order as items.
    Processes in batches of 10 per API call to keep large imports fast and cheap."""
    if not items:
        return []
    if not api_key:
        return [[it["correct_answer"], "Wrong answer 1", "Wrong answer 2", "Wrong answer 3"] for it in items]

    client = _make_client(api_key)
    results = [None] * len(items)
    BATCH_SIZE = 10

    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start:start + BATCH_SIZE]
        numbered = "\n".join(
            f'{i+1}. Q: {it["question"]}\n   A: {it["correct_answer"]}'
            for i, it in enumerate(batch)
        )
        prompt = f"""Here are {len(batch)} flashcard question/answer pairs:

{numbered}

For EACH one, generate exactly 3 plausible but INCORRECT answer choices, the SAME LENGTH, shape and level of detail as its correct answer (the correct answer must not stand out by being longer or more specific), and each one something a half-prepared student could believe. Respond ONLY with valid JSON in this exact format, nothing else:
{{"results": [{{"distractors": ["wrong1", "wrong2", "wrong3"]}}, ...]}}
The "results" array must have exactly {len(batch)} entries, in the same order as the pairs above."""

        try:
            response = client.messages.create(
                model=get_model(),
                max_tokens=1500,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
            parsed = parse_claude_json(raw)["results"]
        except Exception:
            parsed = [{"distractors": ["Wrong answer 1", "Wrong answer 2", "Wrong answer 3"]} for _ in batch]

        for i, it in enumerate(batch):
            distractors = parsed[i]["distractors"] if i < len(parsed) else ["Wrong answer 1", "Wrong answer 2", "Wrong answer 3"]
            choices = distractors + [it["correct_answer"]]
            random.shuffle(choices)
            results[start + i] = choices

    return results


def generate_hint(question_text, correct_answer, choices, api_key):
    """Generate a short, helpful hint for a question without revealing the answer outright.
    Prefers a relevant formula or conversion when the question is calculation-based,
    otherwise gives a conceptual nudge or elimination clue."""
    if not api_key:
        return "Claude isn't available on this computer, so hints aren't available right now."

    client = _make_client(api_key)

    choices_context = f"\nAnswer choices shown: {', '.join(choices)}" if choices else ""

    prompt = f"""Question: {question_text}
Correct answer (do NOT reveal this in your hint): {correct_answer}{choices_context}

Give a short, genuinely helpful hint for a student trying to answer this. Rules:
- If this involves a calculation, formula, or conversion, give the relevant formula or method (e.g. "C = (F - 32) x 5/9") WITHOUT doing the final calculation for them.
- If it's conceptual, give a nudge toward the right idea or help them eliminate obviously wrong choices, without stating the answer.
- Never state or directly imply the final correct answer or choice.
- Keep it to 1-3 sentences, plain and encouraging.

Respond with ONLY the hint text, nothing else - no preamble, no "Hint:" prefix."""

    try:
        response = client.messages.create(
            model=get_model(),
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return _response_text(response).strip()
    except Exception:
        return "Couldn't generate a hint right now — try again in a moment."


def parse_text_import(raw_text, term_delimiter, row_delimiter):
    """Parse Quizlet-style pasted text into a list of {"question": term, "correct_answer": definition}.
    term_delimiter: 'tab' or 'comma' - separates term from definition within a row.
    row_delimiter: 'newline' or 'semicolon' - separates one card from the next."""
    term_sep = "\t" if term_delimiter == "tab" else ","
    rows = raw_text.split("\n") if row_delimiter == "newline" else raw_text.split(";")

    parsed = []
    for row in rows:
        row = row.strip()
        if not row:
            continue
        parts = row.split(term_sep, 1)
        if len(parts) != 2:
            continue
        term, definition = parts[0].strip(), parts[1].strip()
        if term and definition:
            parsed.append({"question": term, "correct_answer": definition})
    return parsed


def parse_quiz_paste(text):
    """Parse a quiz copied from a course site (Brightspace/D2L style result pages):

        Question 1      7 / 7 points
        <question text>
        Unselected
        <choice>
        Selected
        <choice>
        ...
        Feedback
        <explanation>

    Returns a list of card dicts using the choices exactly as written. The
    answer you selected counts as correct only when that question earned full
    points (or the page marks the correct answer itself); otherwise the card
    comes back with no answer and is left unchecked for you to finish."""
    import re
    head = re.compile(r"^\s*Question\s+(\d+)\b[\s\t]*(?:(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*points?)?\s*$", re.I)
    marker_re = re.compile(r"^\s*(Selected|Unselected|Correct answer|Correct Answer|Your answer)\s*$", re.I)
    hide_re = re.compile(r"^\s*(Hide|Show)\s+question\s+\d+\s+feedback\s*$", re.I)

    blocks, cur = [], None
    for raw in text.replace("\r", "").split("\n"):
        m = head.match(raw)
        if m:
            cur = {"earned": float(m.group(2)) if m.group(2) else None,
                   "possible": float(m.group(3)) if m.group(3) else None,
                   "lines": []}
            blocks.append(cur)
        elif cur is not None:
            cur["lines"].append(raw.rstrip())

    cards = []
    for blk in blocks:
        q_lines, choices, feedback = [], [], []
        mode = "q"
        for line in blk["lines"]:
            if hide_re.match(line):
                continue
            mk = marker_re.match(line)
            if mk:
                kind = mk.group(1).lower()
                choices.append({"text": [], "selected": kind == "selected", "marked_correct": kind in ("correct answer",)})
                mode = "choice"
                continue
            if re.match(r"^\s*Feedback\s*$", line, re.I) and choices:
                mode = "feedback"
                continue
            if mode == "q":
                q_lines.append(line)
            elif mode == "choice":
                if line.strip():
                    choices[-1]["text"].append(line.strip())
            else:
                feedback.append(line)
        question = "\n".join(q_lines).strip()
        opts = [{**c, "text": " ".join(c["text"]).strip()} for c in choices]
        opts = [c for c in opts if c["text"]]
        if not question or len(opts) < 2:
            continue

        fb = " ".join(l.strip() for l in feedback if l.strip())
        marked = [c["text"] for c in opts if c["marked_correct"]]
        selected = [c["text"] for c in opts if c["selected"]]
        earned, possible = blk["earned"], blk["possible"]
        if earned is not None and possible:
            full = earned >= possible
        else:
            full = fb.lower().startswith("correct")
        correct = marked or (selected if full else [])

        texts = [c["text"] for c in opts]
        is_tf = sorted(t.lower() for t in texts) == ["false", "true"]
        card = {
            "question": question,
            "question_type": "true_false" if is_tf else ("multi_select" if len(correct) > 1 else "multiple_choice"),
            "choices": texts,
            "correct_answer": None,
            "correct_answers": [],
            "pairs": [],
            "blanks": [],
        }
        if len(correct) > 1:
            card["correct_answers"] = correct
        elif len(correct) == 1:
            card["correct_answer"] = correct[0]
        if is_tf and card["correct_answer"]:
            card["correct_answer"] = "True" if card["correct_answer"].lower() == "true" else "False"
        if not correct:
            card["include"] = False
            card["import_note"] = "This question was marked wrong on the page and the right answer isn't shown. Pick the correct choice, then tick Include."
        cards.append(card)
    return cards


def get_unprocessed_screenshots(processed_files):
    if not os.path.exists(SCREENSHOTS_DIR):
        return []
    all_files = [
        f for f in os.listdir(SCREENSHOTS_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    return sorted(f for f in all_files if f not in processed_files)


# ---------------- Code execution (practice problems) ----------------
# Runs a person's Python submission for a coding practice problem and
# captures its output. This is NOT a true sandbox - Windows has no
# equivalent to Unix's `resource` module for OS-level CPU/memory limits, so
# this relies on a subprocess timeout (stops runaway/infinite-loop code)
# plus a pattern blocklist that catches the practically relevant dangers
# (file deletion, shell/network access) before the code ever runs. The
# threat model here is "protect against an accidental mistake in code the
# person wrote for their own class," not "defend against a determined
# attacker" - someone running Recall already has whatever access their own
# Windows account has regardless of this check.

CODE_EXECUTION_TIMEOUT_SECONDS = 10

CODE_DANGEROUS_PATTERNS = [
    r"\bos\.(remove|rmdir|unlink|system|popen|rename)\b",
    r"\bshutil\.(rmtree|move|copy)\b",
    r"\bsubprocess\.",
    r"\bsocket\.",
    r"\burllib\.",
    r"\brequests\.",
    r"\bopen\s*\([^)]*['\"]\s*[wax]",  # opening a file in write/append/exclusive-create mode
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"__import__",
    r"\bos\.environ\b",
    r"\bctypes\.",
    r"\bpickle\.loads\b",
]


def scan_code_for_dangerous_patterns(code):
    """Returns the matched pattern (as a human-unfriendly regex string) if
    the code contains something on the blocklist, else None. Deliberately
    simple string/pattern matching rather than AST analysis - good enough to
    catch accidental danger, not intended as airtight security."""
    import re as _re
    for pattern in CODE_DANGEROUS_PATTERNS:
        if _re.search(pattern, code):
            return pattern
    return None


def _find_python_interpreter():
    """Locate a real Python interpreter to run student code practice
    submissions with. sys.executable is NOT usable for this when Recall is
    running as a frozen PyInstaller .exe - in that case sys.executable
    points at Recall.exe itself (there's no bundled Python interpreter
    inside a frozen app by default), so shelling out to it doesn't run the
    submitted script at all; it launches an entire second copy of Recall
    (a new Flask server + webview window), which is also why that always
    timed out - the second instance never exits into becoming '10 seconds
    done', it just sits there running its own GUI event loop.
    In source/dev mode (not frozen), sys.executable IS the right Python and
    is used directly, same as before.
    Returns the interpreter path, or None if no usable Python was found."""
    if not getattr(sys, "frozen", False):
        return sys.executable

    import shutil as _shutil

    # 'py' is the Windows Python launcher, present with almost any Python
    # install on Windows even when 'python'/'python3' isn't on PATH; falls
    # back to those names for non-Windows or unusual setups.
    for candidate in ("py", "python", "python3"):
        found = _shutil.which(candidate)
        if found:
            return found

    return None


def run_python_code(code, timeout_seconds=CODE_EXECUTION_TIMEOUT_SECONDS):
    """Execute a Python code submission in a subprocess and capture its
    output. Returns a dict with either {"stdout", "stderr", "returncode"} on
    a completed run (regardless of whether the code itself errored - a
    Python traceback in stderr is a normal, expected outcome to report back,
    not a failure of this function), or {"blocked": reason} /
    {"timed_out": True} / {"no_interpreter": True} for the cases execution
    never happens at all."""
    danger = scan_code_for_dangerous_patterns(code)
    if danger:
        return {"blocked": True, "reason": "This code was blocked because it tries to access files, the network, or the system in a way practice code shouldn't need."}

    interpreter = _find_python_interpreter()
    if not interpreter:
        return {
            "no_interpreter": True,
            "reason": "Couldn't find a Python interpreter on this computer to run practice code with. Install Python from python.org (make sure to check \"Add to PATH\" during install), then restart Recall.",
        }

    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        temp_path = f.name

    try:
        result = subprocess.run(
            [interpreter, temp_path],
            capture_output=True, text=True, timeout=timeout_seconds,
            stdin=subprocess.DEVNULL,  # practice code never needs interactive input;
                                       # explicitly closing stdin avoids a hang if
                                       # submitted code ever calls input() by mistake
        )
        return {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode}
    except subprocess.TimeoutExpired:
        return {"timed_out": True, "reason": f"This code took longer than {timeout_seconds} seconds and was stopped (possible infinite loop)."}
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


def check_code_practice_answer(question, submitted_code):
    """Run a student's code-practice submission and grade it against the
    verified expected output captured when this problem was generated.
    setup_code runs first (word lists, helper functions the notebook already
    defined) followed by the student's own code, same combination pattern
    used to build/verify the reference_solution during generation - so a
    submission is graded under the same conditions the answer key was.
    Returns (is_correct, execution_result) - execution_result is passed
    through as-is so the route/frontend can show stdout/stderr regardless
    of whether the submission was graded correct, wrong, or couldn't run
    at all (blocked/timed out/no interpreter)."""
    setup_code = question.get("setup_code", "") or ""
    combined_code = (setup_code + "\n" + submitted_code) if setup_code.strip() else submitted_code

    execution_result = run_python_code(combined_code)

    if execution_result.get("blocked") or execution_result.get("timed_out") or execution_result.get("no_interpreter"):
        return False, execution_result

    expected_stdout = question.get("expected_stdout", "")
    is_correct = (
        execution_result.get("returncode") == 0
        and execution_result.get("stdout", "").strip() == expected_stdout.strip()
    )
    return is_correct, execution_result


def get_code_practice_feedback(question, submitted_code, execution_result):
    """Ask Claude for TA-style commentary on a code-practice submission that
    was graded incorrect, grounded in the verified reference_solution and
    expected_stdout captured at generation time (not anything Claude is
    asked to re-derive now) plus what the submission's own run actually
    produced. Only meaningful to call on a wrong answer - the route this is
    called from only offers it then."""
    api_key = get_api_key()
    if not api_key:
        raise ValueError("Couldn't find Claude on this computer. Install the Claude app and sign in.")

    return get_code_feedback(
        question.get("question", ""),
        submitted_code,
        execution_result,
        question.get("expected_stdout", ""),
        api_key,
    )



# ---------------- Discrete math logic engine ----------------
# Powers two question types generated from discrete-math material:
# - "symbolic_translation": person builds a logic expression from an English
#   sentence using a symbol-click keyboard (never typed), graded by logical
#   EQUIVALENCE rather than exact match, since a sentence can correctly
#   translate to more than one equivalent expression (P -> Q is the same
#   claim as ~P | Q).
# - "truth_table": person fills in some or all rows of a truth table for a
#   given expression, graded against a table computed directly from the
#   expression - not from anything Claude wrote, so a truth value is never
#   wrong because a model made an arithmetic slip.
#
# Both rely on a token-based expression format rather than parsing typed
# symbol strings: the symbol-builder UI sends an explicit token list like
# ["(", "P", "AND", "Q", ")", "IMPLIES", "NOT", "R"], which sidesteps needing
# to parse ambiguous or malformed free-text logic notation entirely - every
# token is one the person clicked from a fixed, valid keyboard.

from sympy import symbols as _sympy_symbols
from sympy.logic.boolalg import And, Or, Not, Implies, Equivalent, Xor, simplify_logic, truth_table as _sympy_truth_table

LOGIC_PRECEDENCE = {
    "IFF": 1, "XOR": 1,
    "IMPLIES": 2,
    "OR": 3,
    "AND": 4,
    "NOT": 5,
}

LOGIC_BINARY_OPS = {
    "AND": And, "OR": Or, "IMPLIES": Implies, "IFF": Equivalent, "XOR": Xor,
}

# The fixed set of tokens the symbol-builder keyboard is allowed to send.
# Anything outside this set is rejected before ever reaching the parser,
# since these tokens ultimately drive an eval-adjacent construction path
# (sympy's boolean constructors) and must never carry user-authored text.
LOGIC_VALID_VARIABLES = {"P", "Q", "R", "S", "T"}
LOGIC_VALID_OPERATORS = set(LOGIC_PRECEDENCE.keys())
LOGIC_VALID_TOKENS = LOGIC_VALID_VARIABLES | LOGIC_VALID_OPERATORS | {"(", ")"}

# Display symbols for each operator/variable, used when rendering a token
# list back out as readable notation (e.g. for showing the correct answer).
LOGIC_DISPLAY_SYMBOLS = {
    "AND": "∧", "OR": "∨", "NOT": "¬", "IMPLIES": "→", "IFF": "↔", "XOR": "⊕",
}


class LogicParseError(ValueError):
    """Raised when a token sequence from the symbol-builder can't be parsed
    into a valid expression (e.g. mismatched parens, an operator with a
    missing operand). Distinct from ValueError so callers can tell a bad
    expression apart from other validation failures."""
    pass


def validate_logic_tokens(tokens):
    """Reject anything outside the fixed symbol-builder vocabulary before it
    reaches the parser. Returns None if valid, else a human-readable reason."""
    if not tokens:
        return "No expression was built."
    for tok in tokens:
        if tok not in LOGIC_VALID_TOKENS:
            return f"'{tok}' isn't a valid symbol."
    return None


def logic_tokens_to_expr(tokens, sym_cache=None):
    """Convert a token list (from the symbol-builder) into a sympy boolean
    expression tree, respecting standard logic operator precedence
    (NOT > AND > OR > IMPLIES > IFF/XOR) and explicit parentheses. Raises
    LogicParseError on a malformed sequence rather than letting a Python
    exception like IndexError leak out with a confusing message."""
    if sym_cache is None:
        sym_cache = {}

    error = validate_logic_tokens(tokens)
    if error:
        raise LogicParseError(error)

    output = []
    ops = []

    def apply_op():
        if not ops:
            raise LogicParseError("Malformed expression.")
        op = ops.pop()
        if op == "(":
            raise LogicParseError("Mismatched parentheses.")
        if op == "NOT":
            if not output:
                raise LogicParseError("NOT is missing what it applies to.")
            a = output.pop()
            output.append(Not(a))
        else:
            if len(output) < 2:
                raise LogicParseError(f"{op} is missing an operand.")
            b = output.pop()
            a = output.pop()
            output.append(LOGIC_BINARY_OPS[op](a, b))

    for tok in tokens:
        if tok == "(":
            ops.append(tok)
        elif tok == ")":
            while ops and ops[-1] != "(":
                apply_op()
            if not ops:
                raise LogicParseError("Mismatched parentheses.")
            ops.pop()  # discard '('
        elif tok in LOGIC_PRECEDENCE:
            while (ops and ops[-1] != "(" and ops[-1] in LOGIC_PRECEDENCE and
                   ((tok != "NOT" and LOGIC_PRECEDENCE[ops[-1]] >= LOGIC_PRECEDENCE[tok]) or
                    (tok == "NOT" and LOGIC_PRECEDENCE[ops[-1]] > LOGIC_PRECEDENCE[tok]))):
                apply_op()
            ops.append(tok)
        else:
            if tok not in sym_cache:
                sym_cache[tok] = _sympy_symbols(tok)
            output.append(sym_cache[tok])

    while ops:
        apply_op()

    if len(output) != 1:
        raise LogicParseError("Malformed expression.")
    return output[0]


def logic_tokens_to_display(tokens):
    """Render a token list as readable notation with real symbols, e.g.
    ['(', 'P', 'AND', 'Q', ')', 'IMPLIES', 'NOT', 'R'] -> '(P ∧ Q) → ¬R'."""
    parts = [LOGIC_DISPLAY_SYMBOLS.get(tok, tok) for tok in tokens]

    result = ""
    for i, p in enumerate(parts):
        prev = parts[i - 1] if i > 0 else None
        # No leading space for: the first token, right after '(', or right
        # after '¬' (a prefix operator glued to what follows it).
        needs_space = i > 0 and prev != "(" and prev != "¬" and p != ")"
        result += (" " if needs_space else "") + p
    return result


def check_symbolic_translation(given_tokens, correct_tokens):
    """Grade a symbolic-translation answer by logical EQUIVALENCE, not exact
    token match, since a sentence can correctly translate to more than one
    equivalent expression. Returns (is_correct, error) - error is a human-
    readable parse problem if the given tokens don't form a valid expression
    (treated as simply incorrect, not a system error, since a malformed
    attempt is still a wrong answer from the person's perspective)."""
    sym_cache = {}
    try:
        correct_expr = logic_tokens_to_expr(correct_tokens, sym_cache)
    except LogicParseError:
        # The correct answer itself failed to parse - that's a data problem
        # (bad question), not a grading problem, so surface it distinctly.
        return False, "This question's correct answer couldn't be parsed."

    try:
        given_expr = logic_tokens_to_expr(given_tokens, sym_cache)
    except LogicParseError as e:
        return False, str(e)

    is_equivalent = simplify_logic(Equivalent(given_expr, correct_expr)) == True
    return is_equivalent, None


def generate_truth_table(expr_tokens):
    """Compute the real, verified truth table for an expression built from
    symbol-builder tokens. Returns {"variables": [...], "rows": [{"values":
    {...}, "result": bool}, ...]} or raises LogicParseError if the tokens
    don't form a valid expression."""
    expr = logic_tokens_to_expr(expr_tokens)
    variables = sorted((s.name for s in expr.free_symbols))
    sym_objs = [_sympy_symbols(v) for v in variables]

    rows = []
    for combo, result in _sympy_truth_table(expr, sym_objs):
        row_values = {var: bool(val) for var, val in zip(variables, combo)}
        rows.append({"values": row_values, "result": bool(result)})

    return {"variables": variables, "rows": rows}



# lecture text -- that gets read by Claude into a structured study summary first,
# rather than going straight to flashcards like the screenshot/text-import paths
# do. Flashcards can then be generated FROM that summary as a separate step, so
# the summary itself stays around as something to actually read and re-read.

def _extract_ipynb_text(ipynb_path):
    """Extract markdown explanations, code, and execution output from a
    Jupyter notebook, in cell order, so Claude sees the material the way a
    student reading through the notebook would - explanation, then the code
    that implements it, then what running that code actually produced.
    Returns (extracted_text, error) - extracted_text is None on failure."""
    try:
        with open(ipynb_path, "r", encoding="utf-8") as f:
            notebook = json.load(f)
    except json.JSONDecodeError as e:
        return None, f"This .ipynb file isn't valid JSON, so it may be corrupted: {e}"
    except Exception as e:
        return None, f"Couldn't read this .ipynb file: {e}"

    blocks = []
    for cell in notebook.get("cells", []):
        cell_type = cell.get("cell_type")
        source = cell.get("source", [])
        # nbformat allows 'source' to be either a list of lines or one string -
        # both appear in the wild depending on what tool wrote the file.
        text = "".join(source) if isinstance(source, list) else (source or "")
        text = text.strip()

        if cell_type == "markdown" and text:
            blocks.append(f"[Markdown]\n{text}")

        elif cell_type == "code" and text:
            block = f"[Code]\n{text}"
            output_parts = []
            for out in cell.get("outputs", []):
                out_type = out.get("output_type")
                if out_type == "stream":
                    t = out.get("text", [])
                    t = "".join(t) if isinstance(t, list) else t
                    if t.strip():
                        output_parts.append(t.strip())
                elif out_type in ("execute_result", "display_data"):
                    data = out.get("data", {})
                    if "text/plain" in data:
                        t = data["text/plain"]
                        t = "".join(t) if isinstance(t, list) else t
                        if t.strip():
                            output_parts.append(t.strip())
                    elif "image/png" in data or "image/jpeg" in data:
                        # Images in outputs (plots, charts) aren't extracted as
                        # text - noting their presence is more honest than
                        # silently dropping them or trying to stuff base64
                        # image data into a text block Claude would misread
                        # as content.
                        output_parts.append("[This cell produced an image output, not shown here]")
                elif out_type == "error":
                    ename = out.get("ename", "")
                    evalue = out.get("evalue", "")
                    output_parts.append(f"Error: {ename}: {evalue}")

            if output_parts:
                block += "\n(Output: " + " | ".join(output_parts) + ")"
            blocks.append(block)

    extracted = "\n\n".join(blocks)
    if not extracted.strip():
        return None, "This notebook appears to have no readable cells (it may be empty)."
    return extracted, None


def _extract_pptx_text(pptx_path):
    """Extract per-slide text, tables, and speaker notes from a .pptx file.
    Returns (extracted_text, error) - extracted_text is None on failure."""
    try:
        from pptx import Presentation
        prs = Presentation(pptx_path)
        slide_blocks = []
        for i, slide in enumerate(prs.slides, start=1):
            lines = []
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    lines.append(shape.text_frame.text.strip())
                elif shape.has_table:
                    for row in shape.table.rows:
                        row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                        if row_text:
                            lines.append(row_text)
            # Speaker notes often carry the professor's actual explanation, not
            # just the bullet points shown on the slide - kept separate and
            # clearly labeled so Claude can weigh it appropriately rather than
            # treating it as more on-slide bullet text.
            notes_text = ""
            if slide.has_notes_slide:
                notes_text = slide.notes_slide.notes_text_frame.text.strip()

            if not lines and not notes_text:
                continue

            block = f"[Slide {i}]\n" + "\n".join(lines)
            if notes_text:
                block += f"\n(Speaker notes: {notes_text})"
            slide_blocks.append(block)

        extracted = "\n\n".join(slide_blocks)
        if not extracted.strip():
            return None, "This file appears to have no readable text (it may be image-only slides)."
        return extracted, None
    except Exception as e:
        return None, f"Couldn't read this slide file: {e}"


def _find_soffice():
    """Locate the LibreOffice command-line binary. Checks PATH first, then
    falls back to the standard install locations on each OS, since the
    Windows installer commonly does NOT add itself to PATH - relying on
    shutil.which() alone would wrongly report LibreOffice as missing even
    when it's installed and working."""
    import shutil as _shutil

    found = _shutil.which("soffice") or _shutil.which("libreoffice")
    if found:
        return found

    common_paths = [
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        "/usr/bin/soffice",
        "/usr/bin/libreoffice",
    ]
    for path in common_paths:
        if os.path.exists(path):
            return path

    return None


def _convert_ppt_to_pptx(ppt_path):
    """Convert a legacy .ppt file to .pptx using headless LibreOffice, since
    python-pptx can only read the modern .pptx format. Requires LibreOffice
    to be installed on the machine running Recall - if it's missing, this
    fails with a clear message rather than a cryptic subprocess error.
    Returns (converted_path, error) - converted_path is None on failure.
    Caller is responsible for deleting the returned file when done with it."""
    import subprocess
    import tempfile

    soffice = _find_soffice()
    if not soffice:
        return None, (
            "Reading .ppt files requires LibreOffice to be installed on this computer "
            "(used only to convert .ppt to .pptx). Install it from libreoffice.org, "
            "or save the file as .pptx instead."
        )

    out_dir = tempfile.mkdtemp(prefix="recall_ppt_convert_")
    try:
        result = subprocess.run(
            [soffice, "--headless", "--convert-to", "pptx", "--outdir", out_dir, ppt_path],
            capture_output=True, text=True, timeout=90,
        )
        base_name = os.path.splitext(os.path.basename(ppt_path))[0]
        converted_path = os.path.join(out_dir, f"{base_name}.pptx")
        if result.returncode != 0 or not os.path.exists(converted_path):
            detail = (result.stderr or result.stdout or "unknown error").strip()
            return None, f"Couldn't convert this .ppt file: {detail}"
        return converted_path, None
    except subprocess.TimeoutExpired:
        return None, "Converting this .ppt file took too long and was cancelled. Try a smaller file or save it as .pptx directly."
    except Exception as e:
        return None, f"Couldn't convert this .ppt file: {e}"


def build_material_content_blocks(file_path, raw_text):
    """Build the Claude API 'content' list for a material, regardless of what
    kind of input it came from. Exactly one of file_path/raw_text is expected
    to be set - the caller decides which based on what the person provided.
    - .pdf: sent as a native 'document' block (Claude reads PDFs directly)
    - .png/.jpg/.jpeg: sent as an 'image' block, same as the screenshot pipeline
    - .docx: text is extracted locally first (Claude's API has no native docx
      input), then sent as a plain text block
    - .pptx: text extracted per-slide (including speaker notes and any tables),
      labeled with [Slide N] markers, then sent as a plain text block
    - .ppt (legacy format): converted to .pptx first via headless LibreOffice,
      then extracted the same way as .pptx - requires LibreOffice installed
    - .ipynb (Jupyter notebook): markdown cells, code cells, and their
      execution output extracted in cell order, labeled by type
    - raw_text (pasted notes): sent as-is, no file needed
    Returns (content_blocks, warning) for every type except .ipynb, which
    returns a 3rd element (the raw extracted notebook text) so callers don't
    need to re-extract it separately. warning is a human-readable string if
    something about the input needed a fallback (e.g. an unreadable docx),
    else None."""
    if raw_text and raw_text.strip():
        return [{"type": "text", "text": raw_text.strip()}], None

    if not file_path:
        raise ValueError("Either a file or pasted text is required.")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        with open(file_path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")
        return [{
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": data},
        }], None

    if ext in (".png", ".jpg", ".jpeg"):
        with open(file_path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")
        media_type = "image/png" if ext == ".png" else "image/jpeg"
        return [{
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }], None

    if ext == ".docx":
        try:
            import docx
            doc = docx.Document(file_path)
            extracted = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            # Tables are common in syllabi/schedules and paragraph-only extraction
            # misses them entirely, so pull those in too rather than silently
            # dropping tabular content.
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        extracted += "\n" + row_text
            if not extracted.strip():
                return None, "This .docx file appears to have no readable text (it may be image-based or empty)."
            return [{"type": "text", "text": extracted}], None
        except Exception as e:
            return None, f"Couldn't read this .docx file: {e}"

    if ext == ".pptx":
        extracted, err = _extract_pptx_text(file_path)
        if err:
            return None, err
        return [{"type": "text", "text": extracted}], None

    if ext == ".ppt":
        converted_path, err = _convert_ppt_to_pptx(file_path)
        if err:
            return None, err
        try:
            extracted, err = _extract_pptx_text(converted_path)
            if err:
                return None, err
            return [{"type": "text", "text": extracted}], None
        finally:
            if os.path.exists(converted_path):
                os.remove(converted_path)

    if ext == ".ipynb":
        extracted, err = _extract_ipynb_text(file_path)
        if err:
            return None, err
        # Returned as the 3rd element so callers that need the raw notebook
        # text (currently: summarize_material, for later code-practice
        # generation) don't have to re-open and re-parse the file a second
        # time - a single extraction is both faster and can't silently
        # disagree with itself if the second read ever hit a transient error.
        return [{"type": "text", "text": extracted}], None, extracted

    return None, f"Unsupported file type: {ext}. Try PDF, DOCX, PPT, PPTX, PNG, JPG, IPYNB, or paste text directly."


MATERIAL_SUMMARY_MAX_TOKENS = 8000  # ceiling per section-summary call - see summarize_material
TOTAL_FLASHCARD_TARGET = 38  # whole-material target (not per-section) - see generate_flashcards_from_summary for how this divides across sections


def _detect_material_sections(content_blocks, api_key):
    """First pass over a material: identify its actual topic sections (e.g. a
    textbook chapter's numbered subsections, or a slide deck's natural topic
    breaks) WITHOUT summarizing their content yet. Cheap call - output is
    just a list of short section labels (+ slide ranges where available),
    not full text - so it's fine to run on every material before deciding
    whether full per-section summarization is warranted.

    For .pptx-sourced content (the text contains "[Slide N]" markers - see
    _extract_pptx_text), also asks for each section's starting and ending
    slide number. This is what lets _slice_pptx_text_by_slide_range hand
    each subsequent per-section call ONLY that section's own slides,
    instead of resending the entire deck's text on every one of the many
    calls that follow (title, N section summaries, N flashcard passes, N
    walkthrough passes) - for a 100+ slide deck this is the difference
    between every call carrying ~100 slides of input vs. ~15-20, which is
    the actual reason large multi-section decks were slow. Content with no
    slide markers (PDF sent as a native document block, docx/pasted text)
    gets sections with start_slide/end_slide both None, and every
    subsequent call falls back to sending the full content - see
    _summarize_material_section's fallback path.

    Returns a list of {"title": str, "start_slide": int|None, "end_slide": int|None}
    dicts, in document order. Returns a single-item list (whatever title
    Claude infers for the whole thing) if the material reads as one
    cohesive topic with no real subdivisions - e.g. a single short reading
    or a one-topic paper - so short material doesn't get artificially split.

    Raises ValueError on bad/unparseable API response, same as the rest of
    this module's Claude-calling functions."""
    client = _make_client(api_key)

    instruction = """Look at this course material (lecture slides, notes, a chapter, or similar) and identify its actual topic sections IN ORDER - the natural subdivisions a student would study one at a time.

If the material uses numbered subsections (slides/pages showing a number like "2.1", "2.2", "2.3", etc. at the start of their title), GROUP BY THAT NUMBER, not by the rest of the title's wording. This is the most common mistake to avoid: a single numbered section is very often covered across MANY slides that each have a different-sounding sub-title. For example, section "2.3" in a chapter might appear across slides titled "2.3 Converting Between Bases", "2.3 Converting Fractional Numbers", and "2.3 Binary and Hexadecimal Numbers" - these are NOT three separate sections. They are sub-topics of the ONE section "2.3", and must be reported as a SINGLE entry in your output, spanning every slide that carries the "2.3" number, however differently those slides' sub-titles read. The same applies to every other numbered section. A section change happens ONLY when the leading number itself changes (2.3 -> 2.4), never just because the wording after the number changes.

For each numbered section's title in your output, use the number plus the FIRST/main title text you see for that number (e.g. "2.3 Converting Between Bases", not "2.3 Binary and Hexadecimal Numbers" even if that sub-title appears later) - do not invent a combined or generic title, just use the first one, since it's simply a label for the whole numbered section, not a summary of everything inside it.

If a slide within a numbered section's range has NO number of its own at all (e.g. a "Binary Addition and Subtraction" slide sitting among 2.4's slides with no "2.4" printed on it), it still belongs to whichever numbered section surrounds it positionally - do not treat it as its own section or as unnumbered just because the number isn't repeated on every single slide.

Only invent your own topic labels (with no number) if the material has NO numbering or explicit section markers ANYWHERE in it - in that case, use the natural topic breaks the material itself uses, worded to match how the material itself refers to them where possible.

If the material contains "[Slide N]" markers, ALSO report the starting and ending slide number for each section (inclusive) - covering every slide belonging to that number, per the grouping rule above. Every slide should belong to exactly one section (no gaps, no overlaps) - the first section starts at the material's first slide and the last section ends at its last slide. If there are no "[Slide N]" markers in the material, omit start_slide/end_slide entirely (or set them to null).

Do NOT summarize any content yet - only list section titles (and slide ranges if applicable), in the order they appear.

If the material is short enough or narrow enough that it reads as one cohesive topic with no real subdivisions, return just that one topic as a single-item list.

Respond ONLY with valid JSON in this exact format, nothing else:
{"sections": [
  {"title": "2.1 Introduction", "start_slide": 4, "end_slide": 7},
  {"title": "2.2 Core Ideas", "start_slide": 8, "end_slide": 12},
  {"title": "2.3 Converting Between Bases", "start_slide": 13, "end_slide": 30}
]}
(omit start_slide/end_slide, or set them to null, if the material has no slide markers)"""

    content_blocks_with_instruction = content_blocks + [{"type": "text", "text": instruction}]

    response = client.messages.create(
        model=get_model(),
        max_tokens=2048,  # titles + slide ranges only - still never needs to hold real content
        messages=[{"role": "user", "content": content_blocks_with_instruction}],
    )

    raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
    parsed = parse_claude_json(raw)
    sections = []
    for s in parsed.get("sections", []):
        title = (s.get("title") or "").strip()
        if not title:
            continue
        sections.append({
            "title": title,
            "start_slide": s.get("start_slide"),
            "end_slide": s.get("end_slide"),
        })
    return sections


def _slice_text_by_slide_range(full_text, start_slide, end_slide):
    """Extract only the [Slide N]...[Slide M] blocks for one section from
    a full deck's already-extracted text (see _extract_pptx_text's [Slide N]
    markers), so a per-section call can send just that slice instead of the
    whole deck. Pure local string work - no API call. Returns the full text
    unchanged if start_slide/end_slide are None (no slide markers to slice
    by) or if no matching slide markers are found (falls back safely to
    "send everything" rather than silently sending nothing)."""
    if start_slide is None or end_slide is None:
        return full_text

    import re as _re
    markers = list(_re.finditer(r"\[Slide (\d+)\]", full_text))
    if not markers:
        return full_text

    slice_start = None
    slice_end = len(full_text)
    for i, m in enumerate(markers):
        slide_num = int(m.group(1))
        if slice_start is None and slide_num >= start_slide:
            slice_start = m.start()
        if slide_num > end_slide:
            slice_end = m.start()
            break

    if slice_start is None:
        # No slide in this deck falls within the requested range (stale
        # range from a since-edited/regenerated section list) - fall back
        # to the full text rather than returning an empty slice.
        return full_text
    return full_text[slice_start:slice_end].strip()


def _content_blocks_for_section(content_blocks, start_slide, end_slide):
    """Build the content blocks to send for ONE section's own API call -
    sliced to just that section's slides when possible, or the full
    content_blocks unchanged when slicing doesn't apply. Slicing only
    works when content_blocks is exactly one plain-text block (the shape
    _extract_pptx_text/.docx/pasted-text produce) AND that text actually
    contains [Slide N] markers AND a slide range was detected for this
    section - a native PDF 'document' block (base64 bytes, not text) or a
    text block with no slide markers can't be sliced this way, so those
    fall back to sending everything, same as before this optimization
    existed. This is what keeps a 100+ slide .pptx's per-section calls
    down to ~that section's own slides instead of every call resending
    the entire deck - the actual fix for large-deck generation being slow,
    since input size (not just call count) is what scales the wait."""
    if start_slide is None or end_slide is None:
        return content_blocks
    if len(content_blocks) != 1 or content_blocks[0].get("type") != "text":
        return content_blocks

    full_text = content_blocks[0]["text"]
    sliced = _slice_text_by_slide_range(full_text, start_slide, end_slide)
    return [{"type": "text", "text": sliced}]


def _summarize_material_section(content_blocks, section, all_sections, api_key):
    """Second-pass call: produce a full, un-compressed study summary for ONE
    detected section, with the material's other section titles given as
    context so Claude knows what NOT to also cover here (avoids the same
    concept getting summarized twice across adjacent sections, and avoids
    this section silently absorbing content that belongs to a neighbor).
    Gets its own full MATERIAL_SUMMARY_MAX_TOKENS budget, same as a
    single-section material would - this is the change that actually fixes
    lost coverage on large multi-topic material: instead of one shrinking
    budget split across an entire chapter, every section gets a full budget
    of its own.

    section is one {"title", "start_slide", "end_slide"} dict from
    _detect_material_sections; all_sections is the full list of those dicts
    for this material. When section has a slide range, content_blocks is
    sliced to just that range first (see _content_blocks_for_section) so
    this call's input is that section's own slides, not the whole deck."""
    client = _make_client(api_key)
    section_title = section["title"]
    section_content_blocks = _content_blocks_for_section(content_blocks, section.get("start_slide"), section.get("end_slide"))

    other_titles = [s["title"] for s in all_sections if s["title"] != section_title]
    context_note = ""
    if other_titles:
        context_note = f"\n\nThe rest of this material's other sections (covered separately - do not re-explain their content here, only reference them briefly if directly relevant): {', '.join(other_titles)}"

    instruction = f"""You are helping a student understand ONE section of a larger piece of course material: "{section_title}"{context_note}

Read everything provided, but produce a study summary covering ONLY the "{section_title}" section.

Match the summary's length and depth to how much is ACTUALLY in the source material for this section - not to a fixed target. If this section is a handful of slides with brief bullet points and short speaker notes, your summary should be correspondingly compact: capture what's genuinely there, in your own words, without artificially expanding it with invented framing, extra analogies, or elaboration the source doesn't contain. If this section is genuinely dense (long notes, multiple worked problems, extensive detail), then a longer, deeper summary is warranted. The test is always "does this reflect what's actually in the source", never "how much can I write about this topic in general" - you know more about most topics than any one slide deck covers, and adding your own outside knowledge or elaboration inflates the summary beyond what the material itself teaches.

Structure your summary in clear markdown, using ONLY the sections below that the source material actually supports - do not force a heading to exist if there's nothing genuine to put under it:
- ## Overview - 1-3 sentences on what this specific section covers and why it matters
- ## Key Concepts - the distinct ideas actually present in this section's slides/notes, each explained in your own words - proportional to how many distinct ideas are really there, not padded to look thorough
- ## Important Terms - ONLY terms the source material itself defines or treats as key vocabulary - omit this heading if the section doesn't really introduce distinct terminology
- ## Worked Examples - ONLY if the source material contains an actual worked example, analogy, or case (e.g. a numbered problem solved step by step, or a named scenario the slides walk through) - omit this heading entirely if the section is conceptual/bulleted content with no real example in it; do not invent an analogy to fill this section
- ## How It Connects - ONLY a brief, genuine note if this section explicitly references or clearly sets up another section - omit if the connection would just be generic scaffolding

Write for a student trying to actually understand the material, not just memorize it - explain WHY things work the way they do where the source material itself explains or implies why, not by adding outside reasoning it doesn't contain.

Respond ONLY with valid JSON, nothing else. The whole summary is ONE JSON string value, so every literal double-quote character inside your summary text MUST be escaped as \\" (e.g. write \\"a is \\\\\"even\\\\\" by definition\\" not \\"a is "even" by definition\\") and every real line break inside it MUST be written as \\n, not an actual newline - this matters especially for proof-heavy content, which often quotes terms or definitions in a way that breaks unescaped JSON. In this exact format:
{{"summary_markdown": "## Overview\\n...\\n\\n## Key Concepts\\n..."}}"""

    content_blocks_with_instruction = section_content_blocks + [{"type": "text", "text": instruction}]

    # A malformed JSON response from the model is usually a one-off fluke
    # (an unescaped character parse_claude_json's repair pass doesn't
    # catch, a truncated response, etc.) - retry once before giving up,
    # rather than failing the entire multi-section summarization over a
    # single bad response when a second attempt would likely succeed.
    last_error = None
    for attempt in range(2):
        response = client.messages.create(
            model=get_model(),
            max_tokens=MATERIAL_SUMMARY_MAX_TOKENS,
            messages=[{"role": "user", "content": content_blocks_with_instruction}],
        )
        raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
        try:
            parsed = parse_claude_json(raw)
            return parsed.get("summary_markdown", "")
        except json.JSONDecodeError as e:
            last_error = e
            continue

    # Both attempts failed to parse - raise a message that names WHICH
    # section broke (critical for a multi-section material, where an
    # unattributed "Expecting ',' delimiter" error gives no indication of
    # where to even look) instead of letting the raw JSONDecodeError
    # message reach the person as-is.
    raise ValueError(f"Couldn't generate a summary for section \"{section_title}\" - the response wasn't in the expected format after 2 attempts ({last_error}).")


def _suggest_material_title(content_blocks, api_key):
    """Small dedicated call for the material's overall suggested title, kept
    separate from per-section summarization so the title reflects the WHOLE
    material (e.g. "Data Representation" for a chapter with 6 subsections)
    rather than accidentally being derived from whichever section happened
    to be summarized first."""
    client = _make_client(api_key)

    instruction = """Give a short (3-6 word) suggested title for this course material as a whole, based on its actual overall topic (e.g. "Data Representation" or "Cell Respiration & ATP Synthesis") - never guess a course name or number, only the topic.

Respond ONLY with valid JSON in this exact format, nothing else:
{"suggested_title": "..."}"""

    content_blocks_with_instruction = content_blocks + [{"type": "text", "text": instruction}]

    response = client.messages.create(
        model=get_model(),
        max_tokens=256,
        messages=[{"role": "user", "content": content_blocks_with_instruction}],
    )

    raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
    parsed = parse_claude_json(raw)
    return parsed.get("suggested_title", "Untitled material")


def summarize_material(file_path, raw_text, api_key):
    """Read a piece of course material (file or pasted text) and produce a
    structured study summary: key concepts, definitions, and how they connect.
    Returns a dict: {"suggested_title": ..., "summary_markdown": ..., "raw_extracted_text": ..., "sections": [...]}
    raw_extracted_text is only populated for .ipynb sources (where exact code/
    variable fidelity matters for later generating code practice problems) -
    None for everything else, since storing the full raw text of a PDF/PPTX
    on top of its summary would bloat the data file for no current benefit.

    Large multi-topic material (e.g. a full textbook chapter or a long slide
    deck) is handled in two passes so coverage doesn't shrink as the material
    grows: first _detect_material_sections finds the natural topic
    boundaries, then EACH section gets its own full-budget summarization call
    via _summarize_material_section, concatenated together under
    "## Section: <title>" headers into one summary_markdown string - this
    keeps the existing single-string contract every caller (the review UI,
    save-material, flashcard generation) already relies on, while actually
    capturing what a 4000-token single-pass summary of a 100+ slide chapter
    would otherwise compress away. Short/single-topic material (section
    detection returns just one section) skips the multi-call overhead and is
    summarized in one pass, same as before.

    "sections" in the returned dict is the list of detected section titles,
    in order - stored alongside the summary so later steps (flashcard
    generation, guided walkthroughs) can regenerate per-section without
    re-detecting boundaries from scratch every time.

    Raises ValueError with a human-readable message on bad/unreadable input."""
    build_result = build_material_content_blocks(file_path, raw_text)
    content_blocks, warning = build_result[0], build_result[1]
    if content_blocks is None:
        raise ValueError(warning)

    # The notebook text was already extracted once inside
    # build_material_content_blocks above - reuse it instead of re-reading
    # and re-parsing the same file a second time.
    raw_extracted_text = build_result[2] if len(build_result) > 2 else None

    suggested_title = _suggest_material_title(content_blocks, api_key)
    sections = _detect_material_sections(content_blocks, api_key)

    if not sections:
        # Section detection came back empty (shouldn't normally happen, but
        # don't let a parsing fluke block summarization entirely) - fall
        # back to treating the whole material as one section with no
        # slide range (unsliceable - _summarize_material_section falls
        # back to sending the full content_blocks in that case).
        sections = [{"title": suggested_title, "start_slide": None, "end_slide": None}]

    if len(sections) == 1:
        # Single cohesive topic - one full-budget pass covers it, no need
        # for section headers since there's only the one.
        summary_markdown = _summarize_material_section(content_blocks, sections[0], sections, api_key)
    else:
        # Every section's summary call is independent of every other
        # section's (each gets its own sliced/full content_blocks and only
        # a list of OTHER sections' TITLES for context, not their summary
        # text) - same reasoning as the flashcard/walkthrough concurrency
        # below, run all of them at once rather than one after another.
        # This is the biggest wall-clock win of the three: summarization
        # was both the slowest step per-call (largest input even after
        # slide-range slicing) and, until now, the only one still fully
        # sequential.
        import concurrent.futures

        max_workers = min(5, len(sections))
        summaries_by_index = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(_summarize_material_section, content_blocks, section, sections, api_key): i
                for i, section in enumerate(sections)
            }
            for future in concurrent.futures.as_completed(future_to_index):
                index = future_to_index[future]
                summaries_by_index[index] = future.result()

        section_summaries = [
            f"## Section: {sections[i]['title']}\n\n{summaries_by_index[i]}"
            for i in range(len(sections))
        ]
        summary_markdown = "\n\n---\n\n".join(section_summaries)

    return {
        "suggested_title": suggested_title,
        "summary_markdown": summary_markdown,
        "raw_extracted_text": raw_extracted_text,
        # Stored/returned as plain title strings, not the {"title", "start_slide",
        # "end_slide"} dicts _detect_material_sections produces - everything
        # downstream (flashcard/walkthrough generation, the module list,
        # _split_summary_into_sections) matches sections by title against the
        # "## Section: <title>" headers already in summary_markdown, so the
        # slide-range data (only needed transiently, within this one function,
        # to slice input for the calls above) doesn't need to persist past here.
        "sections": [s["title"] for s in sections],
    }


def _extract_delimited_block(full_text, block_type, problem_id):
    """Extract one code block from Claude's delimited-format response, e.g.
    the text between ===SETUP_CODE:p1=== and ===END:p1===. Returns an empty
    string if the block isn't found, rather than raising - a missing
    setup_code/starter_code block just means "not needed", while a missing
    reference_solution is caught separately by the caller (which drops the
    whole problem if it has no solution to verify)."""
    import re as _re
    pattern = rf"===\s*{_re.escape(block_type)}:{_re.escape(problem_id)}\s*===\s*\n(.*?)\n?===\s*END:{_re.escape(problem_id)}\s*==="
    match = _re.search(pattern, full_text, _re.DOTALL)
    if not match:
        return ""
    return match.group(1).strip()


def generate_code_practice_from_notebook(raw_extracted_text, title, api_key):
    """Extract hands-on coding exercises from a notebook's raw content (the
    actual TODO-style prompts and starter code your professor wrote, not a
    summary of them) and produce a reference solution for each. The
    reference solution's expected output is captured by actually RUNNING
    it, not by trusting whatever Claude claims the output would be - same
    principle as the discrete-math engine trusting sympy's computation over
    an LLM's arithmetic. A problem whose reference solution doesn't run
    cleanly is dropped rather than shipped with a broken/unverifiable
    answer key.

    Code fields are extracted via delimiter markers rather than as JSON
    string values - asking an LLM to embed arbitrary multi-line Python
    (which often itself contains quotes, backslashes, f-strings) as a
    correctly-escaped JSON string is fragile even when the model is
    careful, since a single unescaped quote or backslash inside the code
    breaks JSON parsing in a way that can't be reliably auto-repaired
    afterward (an unescaped quote looks structurally identical to a real
    string terminator). Keeping code in delimited blocks outside the JSON
    sidesteps the escaping problem entirely.

    Returns a list of problem dicts shaped like the extracted-question format
    the rest of the app already uses for review-before-save (same as
    flashcard extraction): {"question", "question_type": "code_practice",
    "title", "setup_code", "starter_code", "reference_solution",
    "expected_stdout"}. This lets generated code-practice problems flow
    through the existing /api/save-reviewed review screen and land in a
    real set (with course, progress tracking, and study/test pooling) same
    as every other question type, instead of a separate parallel system."""
    if not api_key:
        raise ValueError("Couldn't find Claude on this computer. Install the Claude app and sign in.")
    if not raw_extracted_text or not raw_extracted_text.strip():
        raise ValueError("This material has no stored notebook content to generate practice problems from.")

    client = _make_client(api_key)

    prompt = f"""Here is the raw content of a Jupyter notebook titled "{title}", with markdown and code cells in order:

{raw_extracted_text}

Find the hands-on coding exercises in this notebook - places where the student is meant to write or complete code themselves (TODO comments, "follow along" instructions, incomplete lines meant to be filled in, etc.). For each one, produce a self-contained practice problem.

For each exercise, provide a "title" (short, 3-6 words) and a "task_description" (a clear, complete description of what to write, written for someone who hasn't seen the notebook - include enough context that the task makes sense standalone).

Only extract genuine hands-on exercises - skip cells that are just demonstrating a concept with no student action implied. If this notebook has no real exercises, return an empty list for "problems".

Respond in exactly this format - a JSON object describing each problem, followed by that problem's code in delimited blocks (NOT inside the JSON):

{{"problems": [
  {{"id": "p1", "title": "...", "task_description": "..."}},
  {{"id": "p2", "title": "...", "task_description": "..."}}
]}}
===SETUP_CODE:p1===
(any code that must run BEFORE the student's code - the word lists, helper functions already defined earlier in the notebook - leave this block empty if nothing is needed)
===END:p1===
===STARTER_CODE:p1===
(any partial/starter code the notebook already provides for the student to complete - leave this block empty if the student starts from scratch)
===END:p1===
===REFERENCE_SOLUTION:p1===
(complete, correct, runnable Python code that solves the task: setup_code + a correct completion of starter_code, ending in whatever print/output statements would show the result - this must be complete working code, not a snippet)
===END:p1===
(repeat the three code blocks for p2, p3, etc. - one set of SETUP_CODE/STARTER_CODE/REFERENCE_SOLUTION blocks per problem "id")

Write the code in these blocks as plain Python - no escaping, no quotes around the whole block, just the raw code exactly as it should run."""

    response = client.messages.create(
        model=get_model(),
        max_tokens=4000,
        messages=[{"role": "user", "content": prompt}],
    )

    full_text = _response_text(response).strip()

    # The JSON object is everything before the first code-block delimiter.
    json_part = full_text.split("===SETUP_CODE:", 1)[0].strip()
    json_part = json_part.replace("```json", "").replace("```", "").strip()
    parsed = parse_claude_json(json_part)

    verified_problems = []
    for p in parsed.get("problems", []):
        problem_id = p.get("id", "")
        if not problem_id:
            continue

        setup_code = _extract_delimited_block(full_text, "SETUP_CODE", problem_id)
        starter_code = _extract_delimited_block(full_text, "STARTER_CODE", problem_id)
        reference_solution = _extract_delimited_block(full_text, "REFERENCE_SOLUTION", problem_id)

        if not reference_solution.strip():
            continue

        # Actually run the reference solution to get a REAL expected output,
        # rather than trusting anything Claude claims it would print.
        run_result = run_python_code(reference_solution)
        if run_result.get("no_interpreter"):
            # This isn't a problem with this specific reference solution -
            # it means there's no way to verify ANY problem right now, so
            # raise immediately instead of silently dropping every problem
            # one by one and returning an empty list with no explanation.
            raise ValueError(run_result.get("reason", "Couldn't find a Python interpreter to verify practice problems with."))
        if run_result.get("blocked") or run_result.get("timed_out"):
            # A reference solution that trips the safety blocklist or times
            # out is not usable as an answer key - drop this problem rather
            # than ship one with no reliable way to check against it.
            continue
        if run_result.get("returncode", 1) != 0:
            # The "correct" solution errored - Claude's generated solution
            # was itself wrong, so this problem has no verified answer key.
            continue

        verified_problems.append({
            "question": p.get("task_description", ""),
            "question_type": "code_practice",
            "title": p.get("title", "Practice problem"),
            "setup_code": setup_code,
            "starter_code": starter_code,
            "reference_solution": reference_solution,
            "expected_stdout": run_result.get("stdout", ""),
        })

    return verified_problems


def get_code_feedback(task_description, submitted_code, execution_result, expected_stdout, api_key):
    """Ask Claude to review a person's code submission and comment on it -
    style, approach, correctness reasoning - like a tutor, not just a
    pass/fail check. Only called when the person explicitly requests
    feedback (a separate action from running the code), since this is the
    one part of code practice that costs an API call per use. Returns a
    plain-text comment string."""
    if not api_key:
        raise ValueError("Couldn't find Claude on this computer. Install the Claude app and sign in.")

    client = _make_client(api_key)

    actual_stdout = execution_result.get("stdout", "")
    actual_stderr = execution_result.get("stderr", "")
    matched_expected = actual_stdout.strip() == expected_stdout.strip() and not actual_stderr

    prompt = f"""A student is working on this coding task:

{task_description}

Their submitted code:
```python
{submitted_code}
```

Running it produced:
STDOUT: {actual_stdout or '(nothing)'}
STDERR: {actual_stderr or '(nothing)'}

Expected output (from a correct reference solution): {expected_stdout or '(nothing)'}

Whether the output exactly matched was already checked automatically ({"it matched" if matched_expected else "it did NOT match"}) - don't just restate that. Give the student a short, specific comment on their APPROACH, like a TA looking over their shoulder - but a TA's job here is to make them think, not to write the solution for them in words instead of code.

Concretely, that means:
- Point at WHERE the gap is (e.g. "your predict function never actually looks at the word sets it was given") rather than dictating the fix step by step.
- Never write out the sequence of operations that would solve it (no "first do X, then do Y, then use Z to get the count") - that is the solution, just narrated in English instead of code, and a student could transcribe it verbatim without understanding it.
- Ask a guiding question or name the ONE concept/method they're missing (e.g. "what does set intersection give you here?") rather than explaining how to apply it.
- If their code is unfinished/stub code (TODOs still empty, `pass`, obviously incomplete), say so plainly and point at what the task is asking for conceptually - don't describe the missing logic for them.
- It's fine to note what's already correct about their approach.

Keep it to a short paragraph, conversational."""

    response = client.messages.create(
        model=get_model(),
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )

    return _response_text(response).strip()


def get_code_practice_hint(task_description, starter_code, reference_solution, api_key):
    """Give a beginner-friendly, pre-submission hint for a code practice
    problem - distinct from get_code_feedback, which reviews an actual
    submission afterward. This is for the "I don't even know where to
    start" moment: someone looking at a blank/stub cell with shaky Python
    syntax fundamentals, not someone who already tried something and got
    it wrong. Can name the actual Python tools/syntax involved (a for loop,
    .split(), set intersection with &, etc) since naming a tool is not the
    same as writing the solution with it - but must never narrate the
    sequence of steps that solves the problem, which would be the same
    spoiler failure as get_code_feedback guards against.
    Only called when the person explicitly asks for a hint, since (like
    Get Feedback) this costs an API call per use."""
    if not api_key:
        raise ValueError("Couldn't find Claude on this computer. Install the Claude app and sign in.")

    client = _make_client(api_key)

    prompt = f"""A student with shaky Python fundamentals is looking at this coding task and doesn't know where to start:

{task_description}

The starter code they're looking at:
```python
{starter_code}
```

Here is a correct reference solution, for YOUR context only - never quote, paraphrase, or describe its sequence of steps to the student:
```python
{reference_solution}
```

Give a short, encouraging hint that helps them get moving. Rules:
- Name the ONE or TWO Python tools/constructs most relevant here (e.g. "you'll want a for loop" or "sets support the & operator for intersection" or "check out the .split() string method") - naming a tool is fine and often exactly what a beginner needs, since they may simply not know it exists.
- Do NOT narrate the sequence of steps that solves the problem (no "first do X, then do Y, then combine them with Z") - that is the solution in prose form, not a hint.
- Do NOT write any code for them, not even a single line or snippet.
- If it would help, suggest a specific doc/concept to look up (e.g. "look up Python's set intersection" or "look up how for loops iterate over a list") rather than explaining how it works yourself in detail.
- Keep it to 2-4 sentences, warm and low-pressure - this student needs confidence, not a lecture.

Respond with ONLY the hint text, no preamble."""

    response = client.messages.create(
        model=get_model(),
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )

    return _response_text(response).strip()


def _split_summary_into_sections(summary_markdown):
    """Split a summary_markdown string back into (section_title, section_body)
    pairs using the "## Section: <title>" headers summarize_material writes
    for multi-section material. If no such headers are present (single-
    section material, or a summary predating section support), returns a
    single pair with title=None so the caller falls back to whole-summary
    generation with no section framing."""
    import re as _re
    marker = _re.compile(r"^## Section: (.+)$", _re.MULTILINE)
    matches = list(marker.finditer(summary_markdown))
    if not matches:
        return [(None, summary_markdown)]

    sections = []
    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(summary_markdown)
        body = summary_markdown[start:end].strip().strip("-").strip()
        sections.append((title, body))
    return sections


def _extract_flashcard_items(parsed_questions, set_name, source_section=None):
    """Shared validation/shaping step used by every flashcard-generation call
    (whole-summary or per-section): turns Claude's raw parsed question dicts
    into the extracted-question shape the review/save UI expects, dropping
    any individual question that fails logic-token validation rather than
    discarding the whole batch over one bad item.

    source_section records which material section (e.g. "2.1 Introduction")
    this question was generated from, or None for material with no section
    structure (single-section material, or a legacy pre-sections summary) -
    lets the module list show per-section flashcard status instead of only
    whole-material status, without needing to guess it after the fact."""
    extracted_items = []
    for q in parsed_questions:
        q_type = q.get("question_type", "multiple_choice")
        item = {
            "set_name": set_name,
            "question": q.get("question", ""),
            "question_type": q_type,
            "choices": q.get("choices", []),
            "correct_answer": q.get("correct_answer"),
            "correct_answers": q.get("correct_answers", []),
            "pairs": [],
            "source_image": None,
            "source_section": source_section,
        }

        if q_type == "symbolic_translation":
            tokens = q.get("correct_tokens", [])
            validation_error = validate_logic_tokens(tokens)
            if validation_error:
                continue
            item["correct_tokens"] = tokens

        elif q_type == "truth_table":
            tokens = q.get("expr_tokens", [])
            validation_error = validate_logic_tokens(tokens)
            if validation_error:
                continue
            try:
                logic_tokens_to_expr(tokens, {})
            except LogicParseError:
                continue
            item["expr_tokens"] = tokens

        elif q_type == "fill_in_blank":
            # The number of ___ markers in the sentence must equal the
            # number of answer entries, or the answer boxes can't line up
            # with the blanks - drop a malformed one rather than save a
            # question that can never be graded correctly.
            blanks = normalize_blanks(q.get("blanks", []))
            if not blanks or count_blanks(item["question"]) != len(blanks):
                continue
            if any(not b["answers"] for b in blanks):
                continue
            if has_only_filler_answers(blanks):
                # A real, observed failure: every accepted answer for some
                # blank is a bare stopword ("is", "always") rather than the
                # actual concept being tested - see has_only_filler_answers.
                continue
            item["blanks"] = blanks
            item["choices"] = []
            item["correct_answer"] = fill_in_blank_answer_display(blanks)

        elif q_type == "multiple_choice":
            # Store the correct answer as the EXACT choice text it refers
            # to (see snap_to_choice for the real bug this prevents). If no
            # choice is close enough to be the stated answer, the question
            # has no reliably-correct option - drop it.
            snapped = snap_to_choice(item["correct_answer"], item["choices"])
            if snapped is None:
                continue
            item["correct_answer"] = snapped

        elif q_type == "multi_select":
            snapped_list = [snap_to_choice(a, item["choices"]) for a in item["correct_answers"]]
            if not snapped_list or any(s is None for s in snapped_list):
                continue
            item["correct_answers"] = snapped_list

        extracted_items.append(item)

    return extracted_items


def _generate_flashcards_for_chunk(chunk_text, title, section_title, api_key, include_discrete_math=False, target_count=8, hard_cap=12):
    """One flashcard-generation call over a single chunk of summary text -
    either one detected section's body, or (for single-section material)
    the whole summary.

    target_count/hard_cap are computed by the caller from a whole-material
    budget (see generate_flashcards_from_summary) - a material with many
    sections gets a SMALLER per-section target than one with few, so the
    material's TOTAL question count stays in a reasonable range regardless
    of how many sections it was split into, rather than each section
    independently deciding its own "reasonable" count and the totals
    stacking up unboundedly (the actual cause of a 7-section material
    producing 90+ questions even after a flat per-section cap)."""
    client = _make_client(api_key)

    discrete_math_instructions = ""
    if include_discrete_math:
        discrete_math_instructions = """

This material includes discrete math / propositional logic content, so also generate questions of these two additional types where the material supports them:

- "symbolic_translation": an English sentence the person translates into a logical expression. Provide "sentence" (the English claim, e.g. "If it rains, I bring an umbrella") and "correct_tokens" (the expression as a token list using ONLY these tokens: variable letters "P","Q","R","S","T" (assign meaning to each in the sentence), operators "AND","OR","NOT","IMPLIES","IFF","XOR", and parentheses "(" ")". Example: [\"P\",\"IMPLIES\",\"Q\"] for "if P then Q". State what each variable stands for in the "question" field, e.g. "Let P = it rains, Q = I bring an umbrella. Translate: If it rains, I bring an umbrella."
- "truth_table": an expression the person completes a truth table for. Provide "expr_tokens" (the expression as a token list, same token vocabulary as above) and "question" naming what to evaluate, e.g. "Complete the truth table for (P ∧ Q) → ¬R".

Only generate these two types from content that's actually about propositional/discrete logic - do not force logic questions onto unrelated material.

This is exam-prep for a course where students talk ABOUT proofs rather than writing complete proofs from scratch: setting a proof up, starting it, ending it, and spotting errors in it. Where this section covers proofs (direct proof, proof by example, exhaustion, generic particular, counterexample/disproof, contrapositive, contradiction), weight toward these formats instead of plain recall:
- Proof setup ("have / want"), as "fill_in_blank": e.g. "To prove directly that the square of any odd integer is odd: Have: n = ___ for some integer k. Want: n² = ___ for some integer m." with blanks [{"answers": ["2k+1"]}, {"answers": ["2m+1"]}].
- Starting a proof, as "fill_in_blank" or "multiple_choice": the correct opening line, e.g. "Suppose n is a ___ but arbitrarily chosen odd integer" -> ["particular"]; or for contradiction, what is assumed first.
- Indirect proof setup, as "fill_in_blank": e.g. "To prove p → q by contrapositive, suppose ___ and show ___." -> [{"answers": ["~q", "not q", "¬q"]}, {"answers": ["~p", "not p", "¬p"]}]; and the matching contradiction setup.
- Ending a proof, as "fill_in_blank" or "multiple_choice": the concluding line / what has been shown, e.g. "Since n² = 2m + 1 where m is an integer, n² is ___ by definition." -> ["odd"].
- Finding the error, as "multiple_choice": put a short flawed proof in the question with numbered steps, and make the choices name which step is wrong and why (one correct, three plausible).
- Choosing the method, as "multiple_choice": which technique fits a given statement best, and why.
- Negations and quantifiers, as "fill_in_blank": e.g. "The negation of ∀x ∈ D, P(x) is ___." -> [{"answers": ["∃x ∈ D, ~P(x)", "there exists x in D such that not P(x)", "∃x∈D,¬P(x)"]}].
- A full proof skeleton, as ONE "fill_in_blank" question spanning several connected sentences with multiple blanks (not just one isolated line) - the kind of thing a student fills in on an exam: e.g. "Theorem: For all integers n, if n is odd then n² is odd.\n\nProof. Let ___ be an arbitrary odd integer. By definition, there exists an integer ___ such that n = 2k + 1. Then n² = (2k+1)² = ___. Since 2(2k²+2k) is an integer, n² = 2m + 1 for some integer m, so n² is ___ by definition." with blanks [{"answers": ["n"]}, {"answers": ["k"]}, {"answers": ["4k²+4k+1", "4k^2+4k+1"]}, {"answers": ["odd"]}] - each blank is still a short answer (a variable, a value, a term), just several of them woven through the SAME connected passage rather than one blank per isolated question. Use this format for the fuller proof-writing practice a written exam actually asks for, alongside (not instead of) the shorter single/double-blank fragments above - a healthy mix of both is ideal.

FORMATTING for this full-proof-skeleton format specifically (matches how a textbook actually lays a proof out on the page, so it doesn't read as one dense run-on paragraph): use REAL newline characters (\n) in the "question" string itself, not just spaces, to separate:
- A short "Theorem:" or "Claim:" line stating what's being proven, followed by a blank line (\n\n).
- "Proof." starting its own paragraph.
- Each distinct logical step or case (e.g. "If a is even, ..." / "If a is odd, ...") on its own line or short paragraph, exactly like a textbook breaks proof cases apart rather than running them together in one sentence. Do NOT write the whole proof as a single unbroken paragraph or a run of hyphen-bulleted clauses mashed with " - " - use actual line breaks the way the source material itself lays the proof out.

CONSISTENCY CHECK for the full-proof-skeleton format specifically - do this before finalizing, since it catches a real observed failure: after writing all the blanks' answers, re-read the ENTIRE passage with your answers substituted in, from start to finish, and confirm every later sentence that USES an earlier blank's value is actually consistent with what that blank says. A concrete example of the failure to avoid: a proof states "Suppose a > ___ and b > ___" (testing what a and b are each greater than), and a LATER line does math that only makes sense if that quantity was √n (e.g. "multiplying gives ab > √n · √n = n") - the blank answers must be "√n" and "√n" in that case, NOT "n" and "n", even though "n" might look like a simpler answer in isolation; substituting "n" would make the later line's arithmetic wrong (n · n = n², not n) and contradict the theorem's own √n statement. If any blank's answer doesn't actually match how a later line depends on it, fix the blank (or the later line) so the whole passage is one internally consistent, mathematically correct proof - never leave a version where reading it start to end reveals a contradiction like this.
Never ask for a complete proof from beginning to end."""

    scope_note = f' section "{section_title}" of' if section_title else ""

    prompt = f"""Here is{scope_note} a study summary on "{title}":

{chunk_text}

Generate approximately {target_count} flashcard-style study questions covering the MOST IMPORTANT distinct concepts above - this is one section within a larger material, and the material as a whole is being kept to a study-able total, so be selective rather than exhaustive. Prioritize the ideas a student most needs to actually understand and remember; consolidate closely related sub-points into single, more substantial questions rather than writing one question per minor detail. It's fine to land a bit above or below {target_count} if the content genuinely calls for it, but do NOT exceed {hard_cap} questions for this section under any circumstances - if you're tempted to go past that, consolidate further rather than add more questions.

For each question, choose the question type that best fits:
- "multiple_choice": one correct answer, 3 plausible distractors
- "true_false": for a genuinely binary conceptual claim
- "multi_select": only when multiple items are correct and it's natural to ask "which of the following"
- "fill_in_blank": a sentence with one or more key terms, values, or short expressions replaced by "___" (exactly three underscores per blank), with "blanks" listing the accepted answer(s) for each blank IN ORDER. Keep each blank's answer short (a word, term, number, or short expression - never a whole sentence) and list every reasonable equivalent form a student might type (e.g. ["contrapositive", "the contrapositive"], ["~p", "not p", "¬p"]). Good for precise terminology, definitions, formulas, and key steps; aim for roughly a quarter of the questions to be fill_in_blank when the content has that kind of precise language.

CRITICAL for fill_in_blank: each blank's answer must be the actual missing CONTENT WORD or expression - a term, a symbol, a formula, a specific value - never a filler/connective word like "is", "not", "always", "the", "a" standing alone UNLESS that word itself is genuinely the precise concept being tested (e.g. "is" is a fine answer for "A relation is ___ if..." only when the blank is testing a real term like "reflexive", not when it's just grammatical glue holding the sentence together). Before finalizing each blank, re-read the FULL sentence with your answer substituted in and confirm it is a complete, factually correct, meaningful statement - if substituting your answer produces something that doesn't actually make sense as a real claim, rewrite the blank's placement or drop the question rather than save something incoherent.

For "multiple_choice", "correct_answer" must be copied EXACTLY, character for character, from one of the entries in "choices" - never reworded.

WRITING RULES FOR EVERY QUESTION (these matter as much as the content):
1. SELF-CONTAINED. A student will see each question on its own, with no deck, slides, handout or syllabus in front of them. NEVER refer to "the slides", "this slide", "the title slide", "the contents slide", "Module 5", "Chapter 3", "Week 2", "the lecture", "the notes", "the reading", "the material", "as described above/below" or anything about how the source is laid out. Do not ask about the structure, order, agenda or table of contents of the source, and never ask which items "the slides say". Ask about the SUBJECT itself (the concept, term, rule, cause, example) and write the facts into the question.
2. NO LENGTH GIVEAWAY. In multiple_choice and multi_select, all choices must be about the same length, the same grammatical shape and the same level of detail. The correct choice must NOT be the longest, the most qualified, or the only one with extra specifics. If the right answer needs a qualifier, give the wrong ones a similar qualifier. Wrong choices must be things a half-prepared student could genuinely believe (real terms and ideas from the same topic), not obviously silly.
3. VARY WHERE THE ANSWER SITS. Do not always put the correct choice first (or in any fixed position).
4. TEST UNDERSTANDING, not wording. Prefer "why", "what happens if", "which situation is an example of", and "what is the difference between" over copying a phrase from the summary. A student who understood the idea should be able to answer it without having seen the exact sentence.{discrete_math_instructions}

Respond ONLY with valid JSON in this exact format, nothing else:
{{"questions": [
  {{"question": "...", "question_type": "multiple_choice", "choices": ["...","...","...","..."], "correct_answer": "...", "correct_answers": []}},
  {{"question": "...", "question_type": "true_false", "choices": ["True","False"], "correct_answer": "True", "correct_answers": []}},
  {{"question": "...", "question_type": "multi_select", "choices": ["...","...","...","..."], "correct_answer": null, "correct_answers": ["...","..."]}},
  {{"question": "...", "question_type": "symbolic_translation", "correct_tokens": ["P","IMPLIES","Q"]}},
  {{"question": "...", "question_type": "truth_table", "expr_tokens": ["(","P","AND","Q",")","IMPLIES","NOT","R"]}},
  {{"question": "... ___ ... ___ ...", "question_type": "fill_in_blank", "blanks": [{{"answers": ["...", "..."]}}, {{"answers": ["..."]}}]}}
]}}"""

    response = client.messages.create(
        model=get_model(),
        max_tokens=8000,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
    try:
        parsed = parse_claude_json(raw)
    except json.JSONDecodeError as e:
        # A malformed response is usually a one-off fluke - retry once
        # before giving up, same reasoning as _summarize_material_section.
        response = client.messages.create(
            model=get_model(),
            max_tokens=8000,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
        try:
            parsed = parse_claude_json(raw)
        except json.JSONDecodeError as e2:
            scope_label = f'section "{section_title}"' if section_title else "this material"
            raise ValueError(f"Couldn't generate flashcards for {scope_label} - the response wasn't in the expected format after 2 attempts ({e2}).")
    questions = parsed.get("questions", [])

    # Hard backstop, not just relying on the prompt's stated ceiling - a
    # material that should have produced a modest question count has
    # twice now produced far more than intended because prompt wording
    # alone wasn't trustworthy enough to prevent over-generation.
    # hard_cap is passed in per-call (a share of the material's total
    # budget), not a fixed module-level constant, so this enforces
    # whatever ceiling THIS section was actually given.
    if len(questions) > hard_cap:
        questions = questions[:hard_cap]

    return questions


def generate_flashcards_from_summary(summary_markdown, title, api_key, include_discrete_math=False):
    """Generate a set of study flashcards FROM an already-produced summary
    (not from the raw material again), so the cards reflect the same
    understanding the person just read rather than re-deriving from scratch.
    Returns a list of extracted-question dicts in the same shape the
    screenshot/text-import review screen already expects, so they can flow
    through the exact same review-and-save UI.

    If summary_markdown contains "## Section: <title>" headers (written by
    summarize_material for multi-section material), flashcards are generated
    PER SECTION, each with its own full generation call and no shared numeric
    cap across sections - this is what actually fixes coverage on a large
    chapter: a 6-section chapter gets 6 independent full-coverage passes
    instead of one pass whose per-topic depth shrinks as the chapter grows.
    Single-section summaries (no headers found) are generated in one pass,
    same as before.

    Each section's generation call is independent of every other section's,
    so - same reasoning as generate_walkthroughs_for_material - all sections
    are generated CONCURRENTLY via a thread pool rather than sequentially,
    cutting wall-clock wait roughly to "the slowest single section" instead
    of the sum of all of them. Does NOT reduce API cost/tokens billed.

    include_discrete_math adds two additional question types suited to logic
    material (symbolic_translation, truth_table) - off by default since
    forcing these onto non-logic material (biology, history, etc.) would
    produce nonsensical questions. The person opts in explicitly per
    material rather than Claude auto-detecting "this looks like discrete
    math", which risks false positives on unrelated content."""
    if not api_key:
        raise ValueError("Couldn't find Claude on this computer. Install the Claude app and sign in.")

    chunks = _split_summary_into_sections(summary_markdown)
    real_chunks = [(section_title, chunk_text) for section_title, chunk_text in chunks if chunk_text.strip()]
    if not real_chunks:
        return []

    # Per-section target/cap are derived from a whole-MATERIAL budget, not
    # decided independently per section - this is what actually keeps a
    # multi-section material's TOTAL count reasonable. Critically, the
    # budget is divided PROPORTIONALLY TO EACH SECTION'S OWN LENGTH, not
    # split flatly across sections - a flat split (total / num_sections)
    # was tried first and is wrong: a section covering ten distinct named
    # items (e.g. "10 Commandments") and a section covering one core idea
    # (e.g. a bare definition) would get the same target, starving the
    # dense section of coverage it genuinely needs while over-supplying
    # the thin one. Section text length is an imperfect but reasonable
    # proxy for how much distinct content a section actually has - a
    # section that needed more words to summarize almost always has more
    # genuinely distinct things worth asking about.
    num_sections = len(real_chunks)
    total_length = sum(len(chunk_text) for _, chunk_text in real_chunks) or 1
    per_section_budgets = {}
    for section_title, chunk_text in real_chunks:
        share = len(chunk_text) / total_length
        target = round(TOTAL_FLASHCARD_TARGET * share)
        # Floor of 3 (a section with real content shouldn't be pushed
        # toward 0-1 questions just because it's short relative to a
        # much longer sibling) and ceiling of 12 (so one dense section
        # still can't consume the entire budget alone) - same bounds as
        # before, just applied to a proportional target instead of a
        # flat one.
        target = max(3, min(12, target))
        per_section_budgets[section_title] = (target, min(15, target + 4))

    import concurrent.futures

    def _generate_one(section_title, chunk_text):
        target_count, hard_cap = per_section_budgets[section_title]
        questions = _generate_flashcards_for_chunk(
            chunk_text, title, section_title, api_key, include_discrete_math,
            target_count=target_count, hard_cap=hard_cap,
        )
        return _extract_flashcard_items(questions, title, source_section=section_title)

    max_workers = min(5, len(real_chunks))
    items_by_index = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(_generate_one, section_title, chunk_text): i
            for i, (section_title, chunk_text) in enumerate(real_chunks)
        }
        for future in concurrent.futures.as_completed(future_to_index):
            index = future_to_index[future]
            items_by_index[index] = future.result()

    all_items = []
    for i in range(len(real_chunks)):
        all_items.extend(items_by_index[i])

    # Final whole-material backstop, on top of the per-section hard_cap
    # already enforced in each _generate_flashcards_for_chunk call. The
    # per-section floor (3, so a section with real content isn't forced
    # toward 0) means a material split into MANY sections can still add
    # up well past TOTAL_FLASHCARD_TARGET even with every section
    # individually behaving (e.g. 20 sections x 3 floor = 60, versus a
    # target of 28) - this catches that case without needing to lower the
    # per-section floor itself, which would risk under-covering a section
    # that genuinely has 3+ distinct things worth asking about.
    total_hard_cap = round(TOTAL_FLASHCARD_TARGET * 1.5)
    if len(all_items) > total_hard_cap:
        all_items = all_items[:total_hard_cap]

    return all_items


def generate_flashcards_for_one_section(summary_markdown, section_title, title, api_key, include_discrete_math=False):
    """Generate flashcards for ONE specific section of a material's summary
    only, leaving every other section untouched - lets a person build up a
    material's flashcard coverage module by module, on their own schedule,
    rather than an all-or-nothing pass across the whole thing every time.

    section_title must match one of the "## Section: <title>" headers in
    summary_markdown exactly (as returned by the material's own stored
    "sections" list) - raises ValueError if no matching section is found,
    so a stale/mistyped section reference fails loudly rather than
    silently generating for the wrong (or no) content.

    Reuses _generate_flashcards_for_chunk (the same single-chunk generator
    generate_flashcards_from_summary loops over internally) so a single
    section generated this way is produced by the identical prompt/logic
    path as when it's generated as part of the full sweep - no separate,
    potentially-diverging code path for "just one section"."""
    if not api_key:
        raise ValueError("Couldn't find Claude on this computer. Install the Claude app and sign in.")

    chunks = _split_summary_into_sections(summary_markdown)
    matching_chunk = next((body for chunk_title, body in chunks if chunk_title == section_title), None)

    if matching_chunk is None:
        raise ValueError(f"Section \"{section_title}\" was not found in this material's summary.")
    if not matching_chunk.strip():
        raise ValueError(f"Section \"{section_title}\" has no content to generate flashcards from.")

    questions = _generate_flashcards_for_chunk(matching_chunk, title, section_title, api_key, include_discrete_math)
    return _extract_flashcard_items(questions, title, source_section=section_title)


# ---------------- Guided walkthroughs ----------------
# A guided walkthrough is a step-by-step teaching sequence for ONE section of
# a material (e.g. "2.3 Converting Between Bases"), distinct from a flat
# flashcard set: instead of one question with one final answer, the person
# works through an explanation, a worked example, then several scaffolded
# steps that check intermediate work (not just a final answer), then one
# unassisted check question - only advancing past a step once they've
# actually gotten it right or seen why not.
#
# Grading philosophy matches check_code_practice_answer/generate_truth_table
# above: wherever a step's answer is a checkable number or short symbolic
# value (the overwhelming majority of steps for a topic like base
# conversion, two's complement, or IEEE-754 bit layout), it is graded by
# exact/normalized comparison against a value captured at generation time -
# never by asking Claude "does this look right" at grading time. Claude is
# only used to author the walkthrough content up front and, on a wrong
# answer, to phrase why - never to decide correctness itself.

WALKTHROUGH_REMEDIATION_THRESHOLD = 3  # check_attempts at/beyond this signals "send the student back to review", not just another retry variant


def _normalize_walkthrough_answer(text):
    """Comparison used for walkthrough step answers: same case normalization
    as normalize_answer, plus collapsing all internal whitespace and
    stripping commas, so "63 r1", "63r1", and "63, R1" all compare equal -
    and stripping leading zeros from otherwise-numeric answers, so "021001"
    and "21001" match too. Digit ORDER is never touched, so "1011" vs
    "1101" (a genuinely different bit pattern/answer) still correctly
    compares unequal - this only forgives formatting, never content.

    Only used as a FALLBACK when _try_numeric_match (below) doesn't apply -
    it does not understand decimals/fractions on its own (a bare digit
    string with a "." is not touched by the isdigit() branch, so "1.50" and
    "1.5" would compare unequal here without that separate numeric path
    running first)."""
    import re as _re
    cleaned = normalize_answer(text).replace(",", "")
    cleaned = _re.sub(r"\s+", "", cleaned)
    if cleaned and cleaned.lstrip("-").isdigit():
        sign = "-" if cleaned.startswith("-") else ""
        cleaned = sign + cleaned.lstrip("-").lstrip("0")
        if cleaned in ("", "-"):
            cleaned = "0"
    return cleaned


def _try_numeric_match(expected_answer, given_answer, tolerance=1e-9):
    """Attempt a numeric-value comparison for answers that are decimals or
    simple fractions - e.g. a floating-point-representation step whose
    correct answer is "1.5" must accept "1.50", "1.5000", or "3/2" as the
    same value, none of which the digit-string normalization in
    _normalize_walkthrough_answer would recognize as equal (it only
    strips leading zeros from whole-number strings, and has no concept of
    fractions at all).

    Returns (True, True) if both sides parse as numbers and are equal
    within tolerance; (True, False) if both parse but differ; (False,
    None) if either side doesn't parse as a plain number/fraction at all
    (e.g. "1011" - a bit pattern, not a value - or "63 r1" - a compound
    answer) so the caller falls back to the string-based comparison
    instead. This never widens what's ACCEPTED as correct beyond genuine
    numeric equivalence - "1.5" vs "1.05" still correctly fails since
    they're different values, not different formats of the same value."""
    def _parse(s):
        s = s.strip()
        if "/" in s and s.count("/") == 1:
            num, _, den = s.partition("/")
            try:
                num_f, den_f = float(num.strip()), float(den.strip())
                if den_f == 0:
                    return None
                return num_f / den_f
            except ValueError:
                return None
        try:
            return float(s)
        except ValueError:
            return None

    expected_val = _parse(expected_answer)
    given_val = _parse(given_answer)
    if expected_val is None or given_val is None:
        return False, None
    return True, abs(expected_val - given_val) < tolerance


def _verify_and_fix_base_conversion(item):
    """Catches a real, observed failure mode: Claude generating a base-
    conversion question (e.g. "Convert 118 (base 10) to base 3", or
    "Convert the binary number 11101010011 to hexadecimal") whose stated
    expected_answer/choices don't actually match the true converted value
    - base conversion is exactly-computable, so this is checked
    deterministically rather than trusted from the generation call, the
    same principle as check_code_practice_answer/generate_truth_table
    for other question types.

    Recognizes several phrasings, all normalized to a common "(base N)"
    form before the core regex runs:
    - "Convert <N> (base <A>) to base <B>" / "Convert <N> to base <B>"
      (base 10 assumed when no source base is named)
    - "<N>₁₀" / "<N>₂" etc. - a Unicode subscript naming the source base
      directly after the number
    - "the binary/hex/hexadecimal/octal/decimal number <N>" - a named
      base as an adjective before the number, rather than a numeral base
      after it
    - "to binary/hex/hexadecimal/octal/decimal" - a named target base,
      rather than "to base <B>"
    Conservatively: if the prompt doesn't match any recognized pattern at
    all, this function does nothing and returns item unchanged, since a
    prompt this doesn't recognize might be a different kind of question
    this verifier isn't built to check.

    If it DOES match and the true converted value doesn't equal
    expected_answer, or doesn't appear anywhere in choices, corrects
    expected_answer to the true value and, if choices exist, replaces
    whichever choice was wrong with the true value (keeping the other
    three as plausible distractors) so the option set stays a real
    4-choice question rather than silently having 0 or 2 correct
    answers. Returns the (possibly corrected) item; never raises - a
    parsing failure inside this function just means "can't verify this
    one, leave it as generated" rather than blocking the whole
    walkthrough over one edge case in the checker itself."""
    import re as _re

    prompt = item.get("prompt", "")

    # Prompts often carry the source base as a Unicode subscript directly
    # attached to the number (e.g. "118₁₀" = 118 base 10, "1010₂" = 1010
    # base 2) rather than spelled out as "(base 10)" - translate any
    # subscript digits immediately following a number into an explicit
    # "(base N)" the regex below can parse, so "Convert 118₁₀ to base 3"
    # and "Convert 118 (base 10) to base 3" are recognized identically.
    _subscript_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    def _expand_subscript_base(m):
        return f"{m.group(1)} (base {m.group(2).translate(_subscript_map)})"
    normalized_prompt = _re.sub(r"(\d+)([₀-₉]+)", _expand_subscript_base, prompt)

    # Named bases, both as a target ("to hexadecimal") and as an adjective
    # naming the source ("the binary number 11101010011") - map every
    # named-base word to its numeral form so one regex handles both
    # numeral-base and named-base phrasing identically. Longest names
    # first (hexadecimal before hex) so a substring match doesn't clip a
    # longer word short.
    _named_bases = [
        ("hexadecimal", "16"), ("hex", "16"),
        ("binary", "2"), ("octal", "8"), ("decimal", "10"),
    ]
    for name, digits in _named_bases:
        # "to <name>" -> "to base <digits>"
        normalized_prompt = _re.sub(
            rf"\bto\s+{name}\b", f"to base {digits}", normalized_prompt, flags=_re.IGNORECASE,
        )
        # "the <name> number <N>" / "<name> number <N>" -> "<N> (base <digits>)"
        # - the source base named BEFORE the number rather than after, so
        # this can't reuse the "(base N)"-after-the-number form directly;
        # instead rewrite forward-reference phrasing into the number-first
        # form the core regex expects, keeping the number itself intact.
        # Number pattern is [0-9A-Fa-f.]+ (not just digits) so a hex-named
        # source number like "2F" is captured whole, not clipped at the
        # first non-decimal character.
        normalized_prompt = _re.sub(
            rf"\bthe\s+{name}\s+number\s+([0-9A-Fa-f.]+)", rf"\1 (base {digits})", normalized_prompt, flags=_re.IGNORECASE,
        )
        normalized_prompt = _re.sub(
            rf"\b{name}\s+number\s+([0-9A-Fa-f.]+)", rf"\1 (base {digits})", normalized_prompt, flags=_re.IGNORECASE,
        )

    match = _re.search(
        r"convert\s+(?:the\s+)?([0-9A-Fa-f.]+)\s*(?:\(base\s*(\d+)\)|base\s*(\d+)|)\s*(?:to|into)\s*base\s*(\d+)",
        normalized_prompt, _re.IGNORECASE,
    )
    if not match:
        return item

    try:
        number_str = match.group(1)
        source_base = int(match.group(2) or match.group(3) or 10)
        target_base = int(match.group(4))
        if "." in number_str:
            # Fractional base conversion isn't handled by this checker -
            # leave it alone rather than risk a wrong "fix" for a case
            # this function was never built to compute correctly.
            return item
        number = int(number_str, source_base if source_base != 10 else 10) if source_base == 10 else int(number_str, source_base)
    except (ValueError, TypeError, AttributeError):
        return item

    if not (2 <= target_base <= 36) or number < 0:
        return item

    true_value = _to_base_string(number, target_base)
    expected = str(item.get("expected_answer", "")).strip()

    # Compare ignoring a trailing base-subscript-as-text if present (e.g.
    # "11101_3" or "11101₃") since some generations include it in the
    # answer text itself - strip a trailing base marker before comparing.
    def _strip_base_suffix(s):
        return _re.sub(r"[_₀-₉]*\s*$", "", _re.sub(r"_\d+$", "", s)).strip()

    expected_clean = _strip_base_suffix(expected)
    choices = item.get("choices", [])
    choices_clean = [_strip_base_suffix(str(c)) for c in choices]

    if expected_clean == true_value and (not choices or true_value in choices_clean):
        return item  # already correct, nothing to fix

    # Mismatch found - correct expected_answer, and if there's a choice
    # list, swap the true value in for whichever entry doesn't match any
    # OTHER known-good distractor reasoning (simplest safe rule: replace
    # the choice that most closely matches the WRONG stated answer, since
    # that's most likely the slot Claude intended as "correct" before
    # miscalculating - falling back to replacing the first choice if no
    # clear match, so the true answer is always present somewhere).
    if choices:
        try:
            replace_idx = choices_clean.index(expected_clean) if expected_clean in choices_clean else 0
        except ValueError:
            replace_idx = 0
        if true_value not in choices_clean:
            choices[replace_idx] = true_value
    item["expected_answer"] = true_value
    return item


def _to_base_string(number, base):
    """Convert a non-negative integer to a string in the given base
    (2-36), digits 0-9 then A-Z for bases above 10 - pure local
    computation, used by _verify_and_fix_base_conversion to independently
    check a generated base-conversion answer against the real value."""
    if number == 0:
        return "0"
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    result = []
    n = number
    while n > 0:
        n, r = divmod(n, base)
        result.append(digits[r])
    return "".join(reversed(result))


def _verify_and_fix_ascii_binary(item):
    """Catches a real, observed failure mode: a question deriving the
    N-bit binary code for a character via its ASCII decimal value (e.g.
    "the 7-bit ASCII binary code for the character '0' (ASCII 48)") whose
    stated expected_answer/choices don't match the true zero-padded
    binary value - same principle as _verify_and_fix_base_conversion
    (deterministic recomputation beats trusting the generation call), for
    a phrasing that verifier's "Convert N to base B" pattern doesn't
    match at all (narrative ASCII-encoding prose, not a formal convert-
    between-bases sentence).

    Recognizes prompts containing "ASCII <N>" (the decimal code point)
    together with a stated bit-width - "<W>-bit" (e.g. "7-bit") - and
    computes the true zero-padded binary independently. Conservatively:
    requires BOTH an explicit ASCII decimal value and an explicit bit
    width to be named in the prompt; if either is missing, does nothing
    and returns item unchanged, since guessing either one risks a wrong
    "fix" for a prompt this checker was never built to fully understand.

    If the true value doesn't equal expected_answer, or doesn't appear
    in choices, corrects expected_answer to the true value and, if
    choices exist, swaps in the true value for whichever choice matches
    the (wrong) stated answer - same replace-one-choice logic as
    _verify_and_fix_base_conversion, so the option set stays a real
    4-choice question. Returns the (possibly corrected) item; never
    raises."""
    import re as _re

    prompt = item.get("prompt", "")

    ascii_match = _re.search(r"ASCII\s+(\d+)", prompt, _re.IGNORECASE)
    width_match = _re.search(r"(\d+)[\s-]*bit", prompt, _re.IGNORECASE)
    if not ascii_match or not width_match:
        return item

    try:
        ascii_value = int(ascii_match.group(1))
        bit_width = int(width_match.group(1))
    except (ValueError, TypeError):
        return item

    if not (0 <= ascii_value <= 1114111) or not (1 <= bit_width <= 32):
        # Sanity bounds - a genuine ASCII/Unicode code point and a
        # plausible bit width. Outside this range is more likely a
        # mis-parse (matched an unrelated number as if it were the ASCII
        # value) than a real edge case this checker should try to fix.
        return item

    true_binary = format(ascii_value, f"0{bit_width}b")
    # If the value needs MORE bits than the stated width, format() won't
    # truncate it - that's a genuine "this question's premise doesn't fit
    # its own stated bit width" situation, which isn't this checker's job
    # to silently paper over by lying about the width - leave it alone.
    if len(true_binary) != bit_width:
        return item

    expected = str(item.get("expected_answer", "")).strip()
    choices = item.get("choices", [])
    choices_str = [str(c).strip() for c in choices]

    if expected == true_binary and (not choices or true_binary in choices_str):
        return item  # already correct

    if choices:
        try:
            replace_idx = choices_str.index(expected) if expected in choices_str else 0
        except ValueError:
            replace_idx = 0
        if true_binary not in choices_str:
            choices[replace_idx] = true_binary
    item["expected_answer"] = true_binary
    return item


def _verify_and_fix_walkthrough_math(walkthrough):
    """Run every available deterministic verifier (currently base
    conversion and ASCII-to-binary encoding) over every guided step,
    retry variant, and check question (+ its variants) in a freshly
    generated walkthrough, correcting any that don't match reality - see
    _verify_and_fix_base_conversion and _verify_and_fix_ascii_binary for
    each checker's own reasoning. More verifiers (e.g. two's complement,
    IEEE-754) can be added the same way: a small checker function, called
    once per item here. Each checker is conservative (does nothing if it
    doesn't recognize the prompt shape), so running several in sequence
    on the same item is safe - at most one of them will actually match
    and touch a given item. Mutates and returns the same walkthrough dict."""
    def _verify_item(item):
        item = _verify_and_fix_base_conversion(item)
        item = _verify_and_fix_ascii_binary(item)
        return item

    for step in walkthrough.get("guided_steps", []):
        _verify_item(step)
        for variant in step.get("retry_variants", []):
            _verify_item(variant)

    check_question = walkthrough.get("check_question")
    if check_question:
        _verify_item(check_question)
        for variant in check_question.get("retry_variants", []):
            _verify_item(variant)

    return walkthrough


def generate_walkthrough_for_section(section_title, section_body, material_title, api_key):
    """Generate one guided walkthrough for a single material section, using
    that section's own full-detail summary body (from summarize_material's
    per-section pass) as the source content - so the walkthrough reflects
    the same depth the person can already read, not a re-compressed version
    of it.

    Returns a dict matching the walkthrough data model:
    {
      "title": section_title,
      "explanation": "...",           # 2-5 sentences, the core "why"
      "worked_example": {
        "prompt": "...",              # the example problem statement
        "steps": ["...", "..."]       # fully solved, shown not asked
      },
      "guided_steps": [
        {
          "prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...",
          "hint": "...", "explanation": "...",
          "retry_variants": [
            {"prompt": "...", "choices": [...], "expected_answer": "...", "hint": "...", "explanation": "..."},
            ...
          ]
        },
        ...
      ],
      "check_question": {
        "prompt": "...", "choices": [...], "expected_answer": "...", "explanation": "...",
        "retry_variants": [{"prompt": "...", "choices": [...], "expected_answer": "...", "explanation": "..."}, ...]
      }
    }

    Every step/variant is now MULTIPLE CHOICE: "choices" is exactly 4
    options (one of which equals "expected_answer" verbatim), rather than
    a free-text field the student types into. Grading (grade_walkthrough_step)
    still just compares the chosen option against expected_answer - the
    comparison logic is unchanged, only how the person supplies their
    answer (picking vs. typing) is different. Distractors are generated
    by Claude alongside the correct answer, same principle as flashcard
    multiple_choice questions elsewhere in this file: plausible wrong
    answers a student might arrive at via a common mistake in the method
    (e.g. an off-by-one remainder, a sign error, a swapped digit), not
    random unrelated values.

    guided_steps break one problem into its intermediate steps (e.g. each
    division-and-remainder step of a base conversion) rather than asking
    only for a final answer - this is the piece a flat flashcard can't do.
    check_question is a fresh, unscaffolded problem of the same type, used
    as the mastery gate.

    retry_variants exist so a wrong answer doesn't just re-show the exact
    same numbers (which would let a student guess-and-check rather than
    actually redo the method) - each variant is a DIFFERENT instance of the
    same problem type/method, generated up front alongside the original so
    a retry is instant (no live API call needed mid-session, keeping retry
    grading exactly as deterministic as first-attempt grading). See
    get_active_step_content for how these get consumed.

    Every expected_answer (original or variant) is meant to be graded by
    grade_walkthrough_step (numeric-aware, then normalized-string
    comparison) against whichever choice the person selected, NOT by
    asking Claude at grading time.
    Raises ValueError on bad/unparseable API response."""
    if not api_key:
        raise ValueError("Couldn't find Claude on this computer. Install the Claude app and sign in.")

    client = _make_client(api_key)

    instruction = f"""You are building a guided, step-by-step learning walkthrough for ONE topic section of a course, similar to how an adaptive learning platform (e.g. ALEKS, McGraw-Hill Connect) teaches a skill: explain briefly, show a fully worked example, then have the student work through their OWN version of the same problem type one step at a time (not just a final answer), then give one unassisted check problem. Every question the student answers is MULTIPLE CHOICE (4 options each) - not free text.

Topic section: "{section_title}" (from course material "{material_title}")

Here is the full study content for this section to build the walkthrough from:

{section_body}

Build a walkthrough with this exact structure:

1. A short explanation (2-5 sentences) of the core idea and WHY it works - not just what the steps are, the underlying reason, so it makes sense even if the way the professor explained it in lecture didn't click.
2. One fully worked example: a realistic problem for this topic, solved completely, broken into clear steps (each step is a short sentence showing the work, e.g. "63 ÷ 3 = 21 remainder 0"). This is SHOWN to the student, not asked.
3. 6-8 guided practice steps (enough for real repetition, like a real practice set rather than a token walkthrough - not just 2-3): a mix of NEW problems of the same type (different numbers/values than the worked example) - some broken into intermediate steps like the worked example, others complete single-shot practice problems of the same skill, so the set functions as genuine repeated practice, not one problem chopped into pieces. Each guided step needs:
   - "prompt": what to ask at this specific step (e.g. "What is 190 ÷ 3? Give the quotient and remainder.")
   - "choices": exactly 4 short options, one of which is the correct answer and three of which are plausible WRONG answers a student might genuinely arrive at from a common mistake in the method (e.g. an off-by-one error, a sign flip, a transposed digit, forgetting a carry) - never random unrelated values, and never so obviously wrong that a guess by elimination trivializes the question
   - "expected_answer": the correct answer, worded EXACTLY as it appears in "choices" (must match one of the 4 choices verbatim)
   - "hint": one sentence nudging toward the method without giving the answer away
   - "explanation": why the correct answer is correct, shown after the student answers (right or wrong). For a multi-step numeric derivation (e.g. repeated division collecting remainders, then reversing and/or padding), do NOT compress the steps into one run-on sentence - state each transformation as its own short clause IN THE ORDER IT ACTUALLY HAPPENS (e.g. "remainders collected in order: 0,0,1. Reversed: 1,0,0. Padded to 4 bits: 0100." - not "we pad then reverse: ..." describing operations out of the order they're actually applied). Every intermediate value you state must be the ACTUAL result of applying the previous step to the ACTUAL previous value - never state a transformed value that doesn't really follow from what came before it.
   - "retry_variants": exactly 2 more complete versions of this SAME step (same method, same difficulty, DIFFERENT numbers/values), each with its own "prompt"/"choices"/"expected_answer"/"hint"/"explanation" (same 4-choices-with-plausible-distractors rules, same explanation-clarity rules above) - these are shown instead of the original if the student answers wrong and tries again, so they must practice the method on fresh numbers rather than re-guessing the same problem
4. One check_question: a fresh, complete, unscaffolded problem of the same type (student solves it in one shot, no intermediate steps, picks from 4 choices) - this is the mastery gate. Same "choices"/"expected_answer"/explanation-clarity format rules as above, and it ALSO needs "retry_variants": exactly 2 more complete versions (same type, different numbers), each with "prompt"/"choices"/"expected_answer"/"explanation", shown on a retry after a wrong answer.

Only build this from content that genuinely supports a step-by-step procedure (conversions, computations, bit-pattern construction, etc). If this section is purely conceptual with no procedural skill to practice (e.g. a definitions-only intro), still produce the explanation and worked_example, but make guided_steps short conceptual multiple-choice checks instead (e.g. "What does the high-order nibble of 10110100 contain?" with choices like ["1011", "0100", "1101", "0110"] and expected_answer "1011") rather than skipping them - retry_variants still apply the same way (different bit patterns, same kind of question).

Respond ONLY with valid JSON in this exact format, nothing else:
{{
  "explanation": "...",
  "worked_example": {{"prompt": "...", "steps": ["...", "..."]}},
  "guided_steps": [
    {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "hint": "...", "explanation": "...",
      "retry_variants": [
        {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "hint": "...", "explanation": "..."}},
        {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "hint": "...", "explanation": "..."}}
      ]}}
  ],
  "check_question": {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "explanation": "...",
    "retry_variants": [
      {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "explanation": "..."}},
      {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "explanation": "..."}}
    ]}}
}}"""

    response = client.messages.create(
        model=get_model(),
        max_tokens=16000,
        messages=[{"role": "user", "content": instruction}],
    )

    raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
    try:
        parsed = parse_claude_json(raw)
    except json.JSONDecodeError as e:
        # A malformed response is usually a one-off fluke - retry once
        # before giving up, same reasoning as _summarize_material_section.
        response = client.messages.create(
            model=get_model(),
            max_tokens=16000,
            messages=[{"role": "user", "content": instruction}],
        )
        raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
        try:
            parsed = parse_claude_json(raw)
        except json.JSONDecodeError as e2:
            raise ValueError(f"Couldn't generate a walkthrough for \"{section_title}\" - the response wasn't in the expected format after 2 attempts ({e2}).")

    guided_steps = parsed.get("guided_steps", [])
    for step in guided_steps:
        step.setdefault("retry_variants", [])
        step.setdefault("choices", [])
        for variant in step["retry_variants"]:
            variant.setdefault("choices", [])
    check_question = parsed.get("check_question", {"prompt": "", "expected_answer": "", "explanation": ""})
    check_question.setdefault("retry_variants", [])
    check_question.setdefault("choices", [])
    for variant in check_question["retry_variants"]:
        variant.setdefault("choices", [])

    return _verify_and_fix_walkthrough_math({
        "title": section_title,
        "explanation": parsed.get("explanation", ""),
        "worked_example": parsed.get("worked_example", {"prompt": "", "steps": []}),
        "guided_steps": guided_steps,
        "check_question": check_question,
        "current_step": 0,        # index into guided_steps the student is currently on
        "completed": False,       # True once check_question has been answered correctly
        "step_attempts": {},      # {step_index_str: attempt_count} - which retry_variant to show next
        "check_attempts": 0,      # same idea for check_question's own retry_variants
    })


def generate_more_practice_steps(walkthrough, material_title, api_key, count=6):
    """"Practice More" - generate a fresh batch of standalone practice
    questions of the SAME skill this walkthrough already covers, appended
    to the end of its existing guided_steps list. Reuses the existing
    guided_steps data model/UI/grading path entirely (each new item has
    the same prompt/choices/expected_answer/hint/explanation/retry_variants
    shape as any other guided step) rather than inventing a separate
    "practice pool" structure - the walkthrough simply gains more steps,
    and current_step naturally continues into them since they're appended
    after whatever was already there (including any already-answered/
    skipped earlier steps, which stay exactly as they were).

    Unlike generate_walkthrough_for_section, this does NOT regenerate the
    explanation or worked_example - the student already has those, has
    presumably already been through the original steps and check
    question, and just wants more reps of the same skill. Uses the
    walkthrough's own explanation/worked_example as context for what
    "the same skill" means, so the new batch matches the original
    difficulty/style rather than drifting.

    Every new item is still MULTIPLE CHOICE with distractors and 2 retry
    variants, same rules as the original generation, and still runs
    through _verify_and_fix_base_conversion (via _verify_and_fix_walkthrough_math's
    per-item logic, applied here directly) for the same correctness
    guarantee. Returns the list of new step dicts (NOT the whole
    walkthrough) - the caller appends them and re-saves."""
    if not api_key:
        raise ValueError("Couldn't find Claude on this computer. Install the Claude app and sign in.")

    client = _make_client(api_key)
    section_title = walkthrough.get("title", "")
    explanation = walkthrough.get("explanation", "")
    worked_example = walkthrough.get("worked_example", {})

    instruction = f"""A student has already worked through a guided walkthrough on "{section_title}" (from course material "{material_title}") and wants MORE practice on the exact same skill - not a new topic, just additional repetitions to build fluency, same style as an ALEKS/McGraw-Hill practice set.

Here is the explanation and worked example they already saw, so you generate MORE of the same kind of practice, at the same difficulty and style (not harder, not easier, not a different sub-skill):

Explanation: {explanation}

Worked example: {worked_example.get('prompt', '')}
{chr(10).join(worked_example.get('steps', []))}

Generate exactly {count} NEW standalone practice questions of this same skill (different numbers/values from anything above and from each other) - multiple choice, 4 options each. Each needs:
- "prompt": the question
- "choices": exactly 4 options, one correct, three plausible wrong answers from common mistakes in the method (never random unrelated values)
- "expected_answer": the correct answer, worded EXACTLY as it appears in "choices"
- "hint": one sentence nudging toward the method without giving the answer away
- "explanation": why the correct answer is correct. For a multi-step numeric derivation (e.g. repeated division collecting remainders, then reversing and/or padding), do NOT compress the steps into one run-on sentence - state each transformation as its own short clause IN THE ORDER IT ACTUALLY HAPPENS (e.g. "remainders collected in order: 0,0,1. Reversed: 1,0,0. Padded to 4 bits: 0100." - not describing operations out of the order they're actually applied). Every intermediate value you state must be the ACTUAL result of applying the previous step to the ACTUAL previous value - never state a transformed value that doesn't really follow from what came before it.
- "retry_variants": exactly 2 more complete versions of this same question (different numbers), same "prompt"/"choices"/"expected_answer"/"hint"/"explanation" format, shown if the student answers wrong and retries

Respond ONLY with valid JSON in this exact format, nothing else:
{{"steps": [
  {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "hint": "...", "explanation": "...",
    "retry_variants": [
      {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "hint": "...", "explanation": "..."}},
      {{"prompt": "...", "choices": ["...","...","...","..."], "expected_answer": "...", "hint": "...", "explanation": "..."}}
    ]}}
]}}"""

    response = client.messages.create(
        model=get_model(),
        max_tokens=12000,
        messages=[{"role": "user", "content": instruction}],
    )

    raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
    parsed = parse_claude_json(raw)

    new_steps = parsed.get("steps", [])
    for step in new_steps:
        step.setdefault("retry_variants", [])
        step.setdefault("choices", [])
        for variant in step["retry_variants"]:
            variant.setdefault("choices", [])
        _verify_and_fix_base_conversion(step)
        _verify_and_fix_ascii_binary(step)
        for variant in step["retry_variants"]:
            _verify_and_fix_base_conversion(variant)
            _verify_and_fix_ascii_binary(variant)

    return new_steps


def add_more_practice_to_walkthrough(walkthrough, material_title, api_key, count=6):
    """Generate a fresh batch of practice steps (see
    generate_more_practice_steps) and append them to this walkthrough's
    guided_steps, resetting completed/current_step so the student is
    dropped right into the new steps rather than back at the already-
    passed check_question - "Practice More" should feel like it picks up
    where they left off, not like restarting. The check_question itself
    and its own retry_variants are left completely untouched (still the
    same mastery gate as before, just re-reached after the new practice).
    Mutates and returns the walkthrough dict."""
    new_steps = generate_more_practice_steps(walkthrough, material_title, api_key, count=count)
    guided_steps = walkthrough.setdefault("guided_steps", [])
    resume_index = len(guided_steps)
    guided_steps.extend(new_steps)
    walkthrough["current_step"] = resume_index
    walkthrough["completed"] = False
    walkthrough.setdefault("step_attempts", {})[str(resume_index)] = 0
    return walkthrough


def generate_walkthroughs_for_material(summary_markdown, material_title, api_key):
    """Generate one walkthrough per detected section of a material's
    summary, reusing the same "## Section: <title>" split flashcard
    generation uses, so walkthrough topics line up exactly with the
    sections the person already sees in the summary and in per-section
    flashcard sets. Single-section material produces a single-item list.
    Returns a list of walkthrough dicts (see generate_walkthrough_for_section),
    in the SAME ORDER as the material's sections regardless of which
    section's API call happens to finish first.

    Each section's walkthrough is entirely independent of every other
    section's (no shared state, no cross-section context needed the way
    summarization's "other sections" note requires), so all of them are
    fired off CONCURRENTLY via a thread pool rather than one after
    another - for a 6-section chapter, wall-clock time becomes roughly
    "however long the slowest single section's generation takes" instead
    of the sum of all 6. This does NOT reduce API cost or token usage at
    all (all 6 calls' tokens are still billed) - it only cuts wall-clock
    wait time, since each call is I/O-bound (waiting on the network), which
    is exactly what a thread pool helps with even under Python's GIL.

    Skips any section with an empty body rather than generating an empty
    walkthrough for it."""
    chunks = _split_summary_into_sections(summary_markdown)
    real_chunks = [(section_title, chunk_text) for section_title, chunk_text in chunks if chunk_text.strip()]
    if not real_chunks:
        return []

    import concurrent.futures

    def _generate_one(section_title, chunk_text):
        title = section_title or material_title
        return generate_walkthrough_for_section(title, chunk_text, material_title, api_key)

    # max_workers capped rather than unbounded - a chapter with many
    # sections shouldn't fire 20+ simultaneous requests at once (harder on
    # the API, harder to reason about if several fail around the same
    # time); 5 concurrent is enough to collapse most materials' wait down
    # to roughly one call's worth of latency while staying a reasonable
    # concurrent load.
    max_workers = min(5, len(real_chunks))
    walkthroughs_by_index = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(_generate_one, section_title, chunk_text): i
            for i, (section_title, chunk_text) in enumerate(real_chunks)
        }
        for future in concurrent.futures.as_completed(future_to_index):
            index = future_to_index[future]
            walkthroughs_by_index[index] = future.result()  # a failed section's exception propagates here, out of the with-block, same as a sequential loop would

    # as_completed yields in COMPLETION order, not submission order - sort
    # back to the material's own section order before returning, so the
    # topic picker always lists sections in the same order regardless of
    # which one's API call happened to finish first.
    return [walkthroughs_by_index[i] for i in range(len(real_chunks))]


def generate_walkthrough_for_one_section(summary_markdown, section_title, material_title, api_key):
    """Generate a walkthrough for ONE specific section only, leaving any
    other already-generated walkthroughs for this material untouched -
    same module-by-module philosophy as generate_flashcards_for_one_section.
    Raises ValueError if section_title isn't found in summary_markdown's
    sections, or if that section's body is empty."""
    chunks = _split_summary_into_sections(summary_markdown)
    matching_chunk = next((body for chunk_title, body in chunks if chunk_title == section_title), None)

    if matching_chunk is None:
        raise ValueError(f"Section \"{section_title}\" was not found in this material's summary.")
    if not matching_chunk.strip():
        raise ValueError(f"Section \"{section_title}\" has no content to build a walkthrough from.")

    return generate_walkthrough_for_section(section_title, matching_chunk, material_title, api_key)


def grade_walkthrough_step(expected_answer, given_answer):
    """Grade one guided_step or check_question answer. Deterministic
    comparison ONLY - no API call, matching the check_code_practice_answer/
    generate_truth_table principle that correctness is decided against a
    captured value, not by asking Claude at grading time.

    Tries a numeric-value comparison first (_try_numeric_match) - this is
    what makes "1.5" == "1.50" == "3/2" for a floating-point-representation
    answer, which pure string normalization can't do. Falls back to
    normalized-string comparison (_normalize_walkthrough_answer) for
    non-numeric or compound answers like "63 r1" or a bit pattern like
    "1011" - digit ORDER still matters there, so this fallback never
    treats "1011" and "1101" as equal. Returns True/False."""
    if not expected_answer:
        return False

    numeric_applicable, numeric_result = _try_numeric_match(expected_answer, given_answer)
    if numeric_applicable:
        return numeric_result

    return _normalize_walkthrough_answer(given_answer) == _normalize_walkthrough_answer(expected_answer)


def _get_active_variant(base_item, attempt_count):
    """Resolve which version of a guided_step or check_question is
    currently active, given how many attempts have already been made on
    it. attempt_count 0 -> the original prompt. attempt_count 1 -> the
    first retry_variant. attempt_count 2 -> the second. Once attempts
    exceed the available variants, cycles back through them (mod) rather
    than erroring or reusing the original indefinitely - so a student who
    keeps missing still always sees a DIFFERENT instance of the problem
    each time, not a frozen final variant repeated forever."""
    variants = base_item.get("retry_variants", [])
    if attempt_count <= 0 or not variants:
        return base_item
    return variants[(attempt_count - 1) % len(variants)]


def advance_walkthrough_step(walkthrough, is_correct, hint_used=False):
    """Update a walkthrough's progress after grading one guided_step
    (NOT the check_question - that's handled separately in the check
    route, since passing the check ends the walkthrough rather than
    advancing to a next step).

    On a correct answer: moves to the next guided step, and resets that
    NEXT step's own attempt counter to 0 (so it starts on its original
    version, not wherever a previous pass through this step number - if
    any - left off).

    On a wrong answer: stays on the same step (so the student sees the
    explanation and can retry) and increments that step's attempt count,
    so the NEXT attempt shows a different retry_variant via
    _get_active_variant instead of repeating the same numbers - mirrors
    the simple stay-or-advance rule used for flashcard mastery (wrong
    resets rather than silently moving on), extended with retry variety.

    hint_used is recorded (hints_used_steps, a list of step indices where
    a hint was used before answering correctly) but does NOT block
    advancement or gate completion the way it does for flashcard mastery -
    a guided step exists specifically to teach the method, so a student
    who needs the hint to get through it is still learning as intended;
    unlike flashcard mastery (which measures unaided recall), blocking
    progress here would punish exactly the struggling-student case this
    mode is built to help. The unassisted check_question (which has no
    hint field at all) remains the actual unaided mastery gate - hint
    usage during guided_steps is stored for future reference (e.g. a
    later retention/analytics view) without affecting current gating."""
    current_step = walkthrough.get("current_step", 0)
    step_attempts = walkthrough.setdefault("step_attempts", {})

    if is_correct:
        if hint_used:
            hints_used = walkthrough.setdefault("hints_used_steps", [])
            if current_step not in hints_used:
                hints_used.append(current_step)
        walkthrough["current_step"] = current_step + 1
        step_attempts[str(current_step + 1)] = 0
    else:
        key = str(current_step)
        step_attempts[key] = step_attempts.get(key, 0) + 1
    return walkthrough


def skip_walkthrough_step(walkthrough):
    """Move past the current guided step WITHOUT grading it - for a
    student confident on this particular step who wants to spend their
    time on the ones they're actually unsure about, rather than being
    forced through every step in strict order. Records the step index in
    skipped_steps (distinct from hints_used_steps) so a future view could
    show "you skipped steps 3, 6" without conflating that with "you
    needed a hint on steps 3, 6" - two different signals. Resets the
    NEXT step's attempt counter to 0, same as a correct answer does, so
    skipping doesn't leave a stale attempt count from an earlier pass."""
    current_step = walkthrough.get("current_step", 0)
    skipped = walkthrough.setdefault("skipped_steps", [])
    if current_step not in skipped:
        skipped.append(current_step)
    walkthrough["current_step"] = current_step + 1
    walkthrough.setdefault("step_attempts", {})[str(current_step + 1)] = 0
    return walkthrough


def get_active_guided_step(walkthrough):
    """Return the currently-active version (original or a retry_variant) of
    whichever guided_step the student is on, or None if they're past all
    guided steps. Used by both the study-view (to show the right prompt)
    and the grading route (to grade against the right expected_answer -
    critical: grading MUST check against the same variant that was shown,
    never silently the original)."""
    guided_steps = walkthrough.get("guided_steps", [])
    current_step = walkthrough.get("current_step", 0)
    if current_step >= len(guided_steps):
        return None
    base_step = guided_steps[current_step]
    attempt_count = walkthrough.get("step_attempts", {}).get(str(current_step), 0)
    return _get_active_variant(base_step, attempt_count)


def get_active_check_question(walkthrough):
    """Same idea as get_active_guided_step but for check_question, whose
    retry count is tracked separately (check_attempts) since it isn't
    indexed by a step number - there's only ever one check_question per
    walkthrough."""
    check_question = walkthrough.get("check_question", {})
    attempt_count = walkthrough.get("check_attempts", 0)
    return _get_active_variant(check_question, attempt_count)


def mark_walkthrough_completed(walkthrough):
    """Mark a walkthrough completed and record when. completed_at is
    recorded now (not yet acted on by any scheduler - this app has no
    timestamp-based spaced-repetition for flashcard mastery either, so a
    one-off retention algorithm just for walkthroughs would be an
    inconsistent half-feature) so a future retention/reassessment pass -
    applied consistently across both flashcards and walkthroughs - has
    the data it needs without a second migration later."""
    walkthrough["completed"] = True
    walkthrough["completed_at"] = datetime.now().isoformat()


def needs_remediation(walkthrough):
    """True once check_attempts has reached WALKTHROUGH_REMEDIATION_THRESHOLD
    failed attempts at the check_question - the signal that cycling through
    more retry_variants of the same check isn't working and the student
    should be pointed back to the explanation/worked_example instead of
    just trying yet another variant of the final problem. This never blocks
    another attempt (the person can still answer_walkthrough_check_route
    again right away) - it's advisory, surfaced by the route so the
    frontend can show a "review the explanation again" prompt alongside
    the next check question rather than silently cycling forever."""
    return walkthrough.get("check_attempts", 0) >= WALKTHROUGH_REMEDIATION_THRESHOLD


def walkthrough_public_view(walkthrough):
    """Summary view of a walkthrough for a topic-picker list: title and
    progress only, no content and no answers - just enough to show what's
    available and how far along the person already is."""
    guided_steps = walkthrough.get("guided_steps", [])
    return {
        "title": walkthrough.get("title", ""),
        "total_steps": len(guided_steps),
        "current_step": walkthrough.get("current_step", 0),
        "completed": walkthrough.get("completed", False),
        "completed_at": walkthrough.get("completed_at"),
    }


def walkthrough_study_view(walkthrough):
    """Full view for actually studying a walkthrough - explanation and
    worked_example are shown in full (they're never graded, so there's no
    answer to protect there), but from guided_steps only the CURRENTLY
    ACTIVE variant's prompt/choices/hint are included (see
    get_active_guided_step - this is the original on a first attempt, or
    the next retry_variant after a wrong answer), and check_question's
    prompt/choices only once every guided step is done - never
    expected_answer or explanation ahead of the person actually
    submitting an attempt for that step/variant (choices themselves are
    fine to expose - showing the options IS the point of multiple choice -
    only which one is correct stays hidden until graded). A guided step's
    own explanation/expected_answer are only ever returned by
    answer_walkthrough_step_route, after grading that specific attempt.

    Choices are shuffled here (not stored pre-shuffled) so the correct
    answer isn't always in the same visual position across different
    students or different visits to the same step."""
    guided_steps = walkthrough.get("guided_steps", [])
    current_step = walkthrough.get("current_step", 0)
    completed = walkthrough.get("completed", False)

    current_step_view = None
    active_step = get_active_guided_step(walkthrough)
    if active_step is not None:
        shuffled_choices = list(active_step.get("choices", []))
        random.shuffle(shuffled_choices)
        current_step_view = {
            "index": current_step,
            "prompt": active_step.get("prompt", ""),
            "choices": shuffled_choices,
            "hint": active_step.get("hint", ""),
        }

    check_question_view = None
    if current_step >= len(guided_steps) and not completed:
        active_check = get_active_check_question(walkthrough)
        shuffled_check_choices = list(active_check.get("choices", []))
        random.shuffle(shuffled_check_choices)
        check_question_view = {
            "prompt": active_check.get("prompt", ""),
            "choices": shuffled_check_choices,
        }

    return {
        "title": walkthrough.get("title", ""),
        "explanation": walkthrough.get("explanation", ""),
        "worked_example": walkthrough.get("worked_example", {"prompt": "", "steps": []}),
        "total_steps": len(guided_steps),
        "current_step": current_step,
        "current_step_view": current_step_view,
        "check_question": check_question_view,
        "completed": completed,
    }


# ---------------- Material storage ----------------

def create_material(data, title, course_id, source_type, summary_markdown, raw_extracted_text=None, sections=None):
    """sections: the ordered list of detected section titles from
    summarize_material (e.g. ["2.1 Introduction", "2.2 Core
    Ideas", ...]), stored so flashcard/walkthrough generation can regenerate
    per-section later without re-running section detection. Defaults to a
    single-item list derived from the title if not provided (e.g. material
    saved through an older client build that predates section detection)."""
    import uuid as _uuid
    material_id = str(_uuid.uuid4())
    data["materials"][material_id] = {
        "title": title.strip() or "Untitled material",
        "course": course_id,
        "source_type": source_type,  # "pdf" | "docx" | "image" | "text" | "notebook"
        "summary_markdown": summary_markdown,
        "raw_extracted_text": raw_extracted_text,  # only populated for notebook sources
        "sections": sections if sections else [title.strip() or "Untitled material"],
        "linked_set_name": None,
        "created_at": datetime.now().isoformat(),
    }
    return material_id


def material_list(data, course_id=None):
    """Return materials, optionally filtered to one course, newest first.
    Excludes the full raw_extracted_text from each entry (can be sizable for
    a whole notebook) in favor of a lightweight has_raw_content flag - the
    full text is only needed when actually generating code practice, which
    reads it directly from storage rather than through this list."""
    items = []
    for mid, m in data["materials"].items():
        item = {k: v for k, v in m.items() if k != "raw_extracted_text"}
        item["id"] = mid
        item["has_raw_content"] = bool(m.get("raw_extracted_text"))
        item["looks_like_discrete_math"] = looks_like_discrete_math(m.get("summary_markdown", ""))
        items.append(item)
    if course_id is not None:
        items = [m for m in items if m["course"] == course_id]
    items.sort(key=lambda m: m.get("created_at", ""), reverse=True)
    return items


def delete_material(data, material_id):
    """Delete a material. Does NOT delete its linked flashcard set (if any) -
    the set is a separate, independently useful thing by that point, and
    deleting a summary shouldn't silently take a person's studied progress
    with it. Callers warn about this distinction before calling."""
    data["materials"].pop(material_id, None)


def link_material_to_set(data, material_id, set_name):
    if material_id in data["materials"]:
        data["materials"][material_id]["linked_set_name"] = set_name


def find_material_for_set(data, set_name):
    """Reverse lookup: given a flashcard set's name, find the material it
    was generated from (if any), so a study session can offer a path into
    that material's code practice without the person needing to navigate
    back to the material page separately. Returns the material dict (with
    an added 'id' key) or None if this set wasn't generated from a material."""
    for material_id, material in data["materials"].items():
        if material.get("linked_set_name") == set_name:
            return {"id": material_id, **material}
    return None


def section_flashcard_counts(data, set_name):
    """For a material's linked flashcard set, count how many questions came
    from each section (via source_section, tagged at generation time) -
    backs the module list's per-section "N cards" / "not generated yet"
    status. Returns {section_title: count}; a section with 0 questions
    (never generated, or all since deleted) simply won't be a key.
    Questions with source_section=None (single-section material, or
    saved before this tracking existed) aren't attributable to any one
    section and are excluded rather than guessed into section 1."""
    counts = {}
    questions = data["sets"].get(set_name, {}).get("questions", [])
    for q in questions:
        section = q.get("source_section")
        if section:
            counts[section] = counts.get(section, 0) + 1
    return counts


# ---------------- Walkthrough storage ----------------
# Walkthroughs are stored top-level, keyed by material_id, as a list (one
# entry per section) - kept independent of the materials dict itself for
# the same reason flashcard sets are: deleting a material shouldn't
# retroactively wipe study progress already made in its walkthroughs
# (delete_material above already follows this same principle for sets).

def save_walkthroughs_for_material(data, material_id, walkthroughs):
    """Store a freshly generated list of walkthroughs for a material,
    OVERWRITING any existing ones for that material_id. Called right after
    generate_walkthroughs_for_material (the FULL sweep) - a person who
    regenerates every section's walkthrough at once gets a clean
    replacement set rather than a mix of old and new. For adding/replacing
    just ONE section's walkthrough, use save_walkthrough_for_one_section
    instead - this function is specifically the all-sections case."""
    data["walkthroughs"][material_id] = walkthroughs


def save_walkthrough_for_one_section(data, material_id, walkthrough):
    """Add or replace ONE section's walkthrough within a material's
    existing walkthrough list, leaving every other section's walkthrough
    (and its student progress - current_step, completed, etc.) untouched.
    Matches by title: if a walkthrough with the same title already exists
    in the list, it's replaced in place (same position) - so regenerating
    one section doesn't shuffle the topic picker's order or duplicate an
    entry. If no existing walkthrough has that title, the new one is
    appended to the end."""
    existing = data["walkthroughs"].setdefault(material_id, [])
    for i, w in enumerate(existing):
        if w.get("title") == walkthrough.get("title"):
            existing[i] = walkthrough
            return
    existing.append(walkthrough)


def get_walkthroughs_for_material(data, material_id):
    """Return the stored list of walkthroughs for a material, or an empty
    list if none have been generated yet."""
    return data.get("walkthroughs", {}).get(material_id, [])


def all_materials_with_walkthroughs(data):
    """List every material that has at least one generated walkthrough,
    for the Guided Learning nav page - a whole-app browsable view
    (grouped by course on the frontend, same convention as the flashcard
    Library) rather than only reachable one material at a time. Each
    entry carries enough for a course-grouped list row: title, course,
    and a rollup of walkthrough progress (not per-topic detail - that's
    what the topic picker inside one material is for)."""
    items = []
    for material_id, walkthrough_list in data.get("walkthroughs", {}).items():
        if not walkthrough_list:
            continue
        material = data["materials"].get(material_id)
        if not material:
            # Material was deleted but its walkthroughs were kept (same
            # survives-deletion principle as flashcard sets) - still
            # worth surfacing, just without a course/title to group by.
            title = "Deleted material"
            course = UNCATEGORIZED_ID
        else:
            title = material.get("title", "Untitled material")
            course = material.get("course", UNCATEGORIZED_ID)

        total_topics = len(walkthrough_list)
        completed_topics = sum(1 for w in walkthrough_list if w.get("completed"))
        items.append({
            "material_id": material_id,
            "title": title,
            "course": course,
            "total_topics": total_topics,
            "completed_topics": completed_topics,
        })
    return items


def get_walkthrough(data, material_id, walkthrough_index):
    """Fetch one walkthrough by its position in a material's walkthrough
    list. Returns None if the material has no walkthroughs or the index is
    out of range (e.g. a stale link to a walkthrough that no longer exists
    after a regeneration produced fewer sections)."""
    walkthroughs = get_walkthroughs_for_material(data, material_id)
    if 0 <= walkthrough_index < len(walkthroughs):
        return walkthroughs[walkthrough_index]
    return None


def progress_breakdown(questions, included_types=None):
    """Return counts of not_studied / still_learning / mastered among the given questions,
    optionally filtered to only the given question types (for a study session in progress)."""
    if included_types is not None:
        questions = [q for q in questions if question_in_scope(q, included_types)]

    not_studied = 0
    still_learning = 0
    mastered = 0
    for q in questions:
        if q.get("mastery", 0) >= q.get("master_at", MASTERED_LEVEL):
            mastered += 1
        elif q.get("attempted", False):
            still_learning += 1
        else:
            not_studied += 1

    return {
        "total": len(questions),
        "not_studied": not_studied,
        "still_learning": still_learning,
        "mastered": mastered,
    }


def build_test_pool(data, per_set_count=5, total_cap=50):
    """Sample up to per_set_count random questions from each set, capped at total_cap overall.
    Each sampled question is tagged with its source set name so results can be attributed later.
    Sets with fewer than per_set_count questions contribute all of their questions."""
    pool = []
    for set_name, set_data in data.get("sets", {}).items():
        questions = set_data.get("questions", [])
        if not questions:
            continue
        sample_size = min(per_set_count, len(questions))
        sampled = random.sample(questions, sample_size)
        for q in sampled:
            pool.append({"set_name": set_name, "question": q})

    random.shuffle(pool)
    return pool[:total_cap]


def set_summary(set_name, set_data):
    questions = set_data["questions"]
    breakdown = progress_breakdown(questions)
    return {"name": set_name, "course": set_data.get("course", UNCATEGORIZED_ID), **breakdown}


def unified_library_items(data, course_id=None):
    """Merge sets and materials into one list, as the person's single mental
    model of "the stuff in a course" - a material with a linked set becomes
    ONE row carrying both the material's identity (title, source type,
    upload date) and the set's study progress (mastered/total, etc), rather
    than showing as two separate, seemingly-duplicate entries. A material
    with no set yet (nothing generated from it) shows as its own row with
    no progress data. A set with no source material (e.g. built from
    Screenshot Bot) shows as its own row with no material metadata.

    Every item has a "kind": "linked" (material+set merged), "material_only"
    (material, nothing generated from it yet), or "set_only" (set with no
    source material). The course shown/filtered on is always the SET's
    course for a linked item, not the material's - study progress lives on
    the set, and a person filtering "show me this course's stuff" is asking
    where the studyable thing lives, not where the source file happens to
    be filed. A material can still be moved to a different course than its
    linked set independently (they're separate objects under the hood) -
    if that happens, the item surfaces under the set's course, and the
    material's own course becomes purely informational until they're
    reconciled by moving one to match the other."""
    materials_by_linked_set = {}
    material_only_items = []

    for mid, m in data["materials"].items():
        linked_set = m.get("linked_set_name")
        if linked_set and linked_set in data["sets"]:
            materials_by_linked_set[linked_set] = (mid, m)
        else:
            # Either never generated anything, or its linked set was since
            # deleted (linked_set_name pointing at nothing real anymore) -
            # either way, this material has no active set backing it right
            # now, so it stands alone.
            material_only_items.append({
                "kind": "material_only",
                "id": mid,
                "name": m.get("title", "Untitled material"),
                "course": m.get("course", UNCATEGORIZED_ID),
                "source_type": m.get("source_type"),
                "has_raw_content": bool(m.get("raw_extracted_text")),
                "created_at": m.get("created_at"),
            })

    items = list(material_only_items)

    for set_name, set_data in data["sets"].items():
        breakdown = progress_breakdown(set_data["questions"])
        set_course = set_data.get("course", UNCATEGORIZED_ID)
        linked = materials_by_linked_set.get(set_name)
        if linked:
            mid, m = linked
            items.append({
                "kind": "linked",
                "name": set_name,
                "material_id": mid,
                "course": set_course,
                "source_type": m.get("source_type"),
                "has_raw_content": bool(m.get("raw_extracted_text")),
                "created_at": m.get("created_at"),
                **breakdown,
            })
        else:
            items.append({
                "kind": "set_only",
                "name": set_name,
                "course": set_course,
                "created_at": None,
                **breakdown,
            })

    if course_id is not None:
        items = [it for it in items if it["course"] == course_id]

    # Sets (linked or not) first, newest-created first among those with a
    # date, matching how each half used to sort on its own (set list had no
    # inherent order, materials sorted newest-first) - material_only items
    # naturally interleave by date since they carry a created_at too.
    items.sort(key=lambda it: it.get("created_at") or "", reverse=True)
    return items


# ---------------- Course folders ----------------

def create_course(data, name):
    """Create a new course folder and return its id. Names are allowed to repeat
    (two different semesters of the same course number, say) since the id, not
    the name, is the source of truth everywhere else."""
    import uuid as _uuid
    course_id = str(_uuid.uuid4())
    data["courses"][course_id] = {"name": name.strip() or "Untitled course"}
    return course_id


def rename_course(data, course_id, new_name):
    """Rename an existing course. Uncategorized is a synthetic bucket with
    no real entry in data["courses"] (see course_list/UNCATEGORIZED_ID) -
    renaming IT specifically means turning it into a real course for the
    first time: create a real course entry with the new name, then move
    every set and material currently sitting in Uncategorized over to that
    new course id, so nothing is silently left behind in a bucket that no
    longer has a name anyone chose. Returns the id renaming actually
    affected (unchanged for a normal course, the newly-created id when
    Uncategorized was the target) so callers can update anything keyed by
    course id (e.g. a currently-open course-filtered view)."""
    new_name = new_name.strip()
    if not new_name:
        return course_id

    if course_id == UNCATEGORIZED_ID:
        new_course_id = create_course(data, new_name)
        for sd in data["sets"].values():
            if sd.get("course", UNCATEGORIZED_ID) == UNCATEGORIZED_ID:
                sd["course"] = new_course_id
        for md in data["materials"].values():
            if md.get("course", UNCATEGORIZED_ID) == UNCATEGORIZED_ID:
                md["course"] = new_course_id
        return new_course_id

    if course_id in data["courses"]:
        data["courses"][course_id]["name"] = new_name.strip() or data["courses"][course_id]["name"]

    return course_id


def delete_course(data, course_id):
    """Delete a course folder and every set and material inside it. Callers
    are expected to have already warned the user this is destructive - this
    function does not ask again."""
    if course_id == UNCATEGORIZED_ID:
        # Uncategorized is a standing bucket, not a real course - clear its
        # sets and materials instead of deleting the folder concept itself,
        # so future unsorted content still has somewhere to land.
        sets_to_delete = [name for name, sd in data["sets"].items() if sd.get("course") == course_id]
        for name in sets_to_delete:
            del data["sets"][name]
        materials_to_delete = [mid for mid, md in data["materials"].items() if md.get("course") == course_id]
        for mid in materials_to_delete:
            del data["materials"][mid]
        return

    sets_to_delete = [name for name, sd in data["sets"].items() if sd.get("course") == course_id]
    for name in sets_to_delete:
        del data["sets"][name]
    materials_to_delete = [mid for mid, md in data["materials"].items() if md.get("course") == course_id]
    for mid in materials_to_delete:
        del data["materials"][mid]
    data["courses"].pop(course_id, None)


def move_set_to_course(data, set_name, course_id):
    if set_name in data["sets"]:
        data["sets"][set_name]["course"] = course_id


def move_material_to_course(data, material_id, course_id):
    if material_id in data["materials"]:
        data["materials"][material_id]["course"] = course_id


def course_list(data):
    """Return courses with their item counts, Uncategorized last if it has
    anything in it. Counts come from unified_library_items rather than
    summing raw len(sets)+len(materials) directly, because a material with
    a linked set is ONE item in the unified view (see
    unified_library_items) - counting both the set and its linked material
    separately would double-count it and show a number bigger than what
    the person actually sees when they open that course.
    Uncategorized is treated as count-driven rather than requiring an entry
    in data["courses"] - a fresh install with no legacy sets never
    backfills that key, but a set can still be moved there manually later,
    so presence in the sidebar should depend on whether it actually holds
    anything, not on whether the bucket was pre-created."""
    counts = {}
    for it in unified_library_items(data):
        cid = it.get("course") or UNCATEGORIZED_ID
        counts[cid] = counts.get(cid, 0) + 1

    result = []
    for cid, cdata in data["courses"].items():
        if cid == UNCATEGORIZED_ID:
            continue
        result.append({"id": cid, "name": cdata["name"], "set_count": counts.get(cid, 0)})

    if counts.get(UNCATEGORIZED_ID, 0) > 0:
        result.append({"id": UNCATEGORIZED_ID, "name": "Uncategorized", "set_count": counts[UNCATEGORIZED_ID]})

    return result


# Question types that are all just "a fact/idea in a different shape" - any of
# them can be re-presented as multiple choice, and short-answer ones as
# fill-in-the-blank. The specialized drills (truth_table, symbolic_translation,
# code_practice) are separate SKILLS, not the same fact reformatted, so they
# stay strict: off means off.
KNOWLEDGE_FAMILY_TYPES = {"multiple_choice", "true_false", "multi_select", "matching", "fill_in_blank"}


def question_in_scope(q, included_types):
    """Whether a question belongs in a study session for these type toggles.
    A question whose own type is on is always in. A knowledge-family question
    whose type is OFF stays in as long as a format it can be converted INTO
    (multiple choice or fill-in-the-blank) is on - turning a type off changes
    how a concept is shown, it doesn't make the concept vanish. This is the fix
    for concepts that only ever existed as one question type silently dropping
    out of a session whenever that type was unchecked."""
    q_type = q.get("question_type", "multiple_choice")
    if q_type in included_types:
        return True
    return q_type in KNOWLEDGE_FAMILY_TYPES and (
        "multiple_choice" in included_types or "fill_in_blank" in included_types
    )


def get_pool(questions, included_types):
    return [
        q for q in questions
        if question_in_scope(q, included_types)
        and q.get("mastery", 0) < q.get("master_at", MASTERED_LEVEL)
    ]


def pick_next_question(questions, included_types):
    pool = get_pool(questions, included_types)
    if not pool:
        return None
    weights = [(q.get("master_at", MASTERED_LEVEL) - q.get("mastery", 0)) for q in pool]
    return random.choices(pool, weights=weights, k=1)[0]


def effective_display_mode(question, force_mode):
    q_type = question.get("question_type", "multiple_choice")

    # Matching, multi-select, code practice, and the discrete-math types
    # always render as themselves - there's no meaningful "typed" or
    # alternate mode for any of these (unlike multiple_choice, which can
    # optionally force a typed free-response mode via force_mode).
    if q_type == "matching":
        return "matching"
    if q_type == "multi_select":
        return "multi_select"
    if q_type == "true_false":
        return "true_false"
    if q_type == "symbolic_translation":
        return "symbolic_translation"
    if q_type == "truth_table":
        return "truth_table"
    if q_type == "code_practice":
        return "code_practice"
    if q_type == "fill_in_blank":
        # Must be listed explicitly - an unrecognized type falls through to
        # "multiple_choice" below, which would send it through
        # ensure_choices_exist and trigger a paid distractor-generation
        # call for a question that was never meant to have choices.
        return "fill_in_blank"
    return "multiple_choice"


# ---------------- Format conversion (type toggles as a preference) ----------------

_TYPE_LABELS = {
    "multiple_choice": "multiple choice", "true_false": "true / false",
    "multi_select": "multi-select", "matching": "matching", "fill_in_blank": "fill in the blank",
}


def _norm(text):
    return normalize_answer(str(text))


def _is_short_answer(text, max_words=3, max_chars=30):
    t = str(text or "").strip()
    return bool(t) and len(t.split()) <= max_words and len(t) <= max_chars


def _answer_shape(text):
    t = str(text)
    return (
        any(ch.isdigit() for ch in t),
        any(not ch.isalnum() and not ch.isspace() for ch in t),
        min(len(t.split()), 4),
    )


def _collect_answer_pool(all_questions, exclude_id):
    """Short answers from OTHER questions in the same set - free raw material
    for plausible wrong options when a fill-in-the-blank is shown as multiple
    choice, so most conversions need no API call at all."""
    pool = []
    for q in all_questions:
        if q.get("id") == exclude_id:
            continue
        t = q.get("question_type", "multiple_choice")
        if t == "fill_in_blank":
            for b in q.get("blanks") or []:
                if b.get("answers"):
                    pool.append(str(b["answers"][0]))
        elif t == "matching":
            pool += [str(p.get("answer", "")) for p in q.get("pairs") or []]
        elif t == "multi_select":
            pool += [str(a) for a in q.get("correct_answers") or []]
        elif q.get("correct_answer"):
            pool.append(str(q["correct_answer"]))
    return [a for a in pool if a.strip() and len(a) <= 60]


def _pick_distractors(correct, accepted, pool, n=3):
    """Choose n wrong options of the same 'shape' as the correct answer (has
    digits / symbols / similar word count and length), so a numeric blank
    isn't padded with vocabulary words that are obviously wrong by elimination.
    Returns fewer than n if the pool can't supply enough good ones."""
    excluded = {_norm(a) for a in accepted} | {_norm(correct)}
    shape = _answer_shape(correct)
    seen, good = set(), []
    for cand in pool:
        key = _norm(cand)
        if key in excluded or key in seen:
            continue
        seen.add(key)
        cs = _answer_shape(cand)
        if cs[0] == shape[0] and cs[1] == shape[1] and abs(cs[2] - shape[2]) <= 1 \
                and abs(len(cand) - len(correct)) <= max(8, len(correct)):
            good.append(cand)
    random.shuffle(good)
    return good[:n]


def _fill_other_blanks(text, blanks, keep_idx):
    """Rewrite a fill-in-blank sentence so only blank #keep_idx stays a blank
    and every other blank shows its (first) correct answer."""
    counter = {"i": -1}
    def _repl(m):
        counter["i"] += 1
        i = counter["i"]
        if i == keep_idx:
            return "___"
        answers = blanks[i]["answers"] if i < len(blanks) else []
        return answers[0] if answers else "___"
    return _blank_marker_re().sub(_repl, text or "")


def _derive_mc_from_fill_in_blank(q, all_questions, api_key):
    blanks = normalize_blanks(q.get("blanks", []))
    usable = [i for i, b in enumerate(blanks) if b["answers"]]
    if not usable:
        return None
    idx = random.choice(usable)
    correct = blanks[idx]["answers"][0]
    text = _fill_other_blanks(q.get("question", ""), blanks, idx)
    if len(blanks) > 1:
        text += "\n\n(Choose the option that correctly fills the blank.)"

    distractors = _pick_distractors(correct, blanks[idx]["answers"], _collect_answer_pool(all_questions, q.get("id")))
    if len(distractors) < 3:
        cache = q.setdefault("derived_choices", {})
        cached = cache.get(str(idx))
        if cached:
            distractors = [d for d in cached if _norm(d) != _norm(correct)][:3]
        elif api_key:
            try:
                generated = generate_distractors(text, correct, api_key)
                distractors = [d for d in generated if _norm(d) != _norm(correct)][:3]
                if len(distractors) >= 2:
                    cache[str(idx)] = distractors
            except Exception:
                distractors = distractors  # fall through to the length check below
    if len(distractors) < 2:
        return None
    derived = dict(q)
    derived.update({
        "question_type": "multiple_choice", "question": text,
        "choices": distractors + [correct], "correct_answer": correct,
        "correct_answers": [], "blanks": [],
    })
    derived.pop("generated_choices", None)
    return derived


def _derive_mc(q, all_questions, api_key):
    t = q.get("question_type", "multiple_choice")
    if t == "true_false":
        correct = str(q.get("correct_answer") or "").strip()
        if _norm(correct) not in ("true", "false"):
            return None
        derived = dict(q)
        derived.update({"question_type": "multiple_choice", "choices": ["True", "False"],
                        "correct_answer": "True" if _norm(correct) == "true" else "False"})
        return derived
    if t == "multi_select":
        correct_list = [str(a) for a in q.get("correct_answers") or []]
        wrong = [c for c in q.get("choices") or [] if _norm(c) not in {_norm(a) for a in correct_list}]
        if not correct_list or not wrong:
            return None
        pick = random.choice(correct_list)
        random.shuffle(wrong)
        derived = dict(q)
        derived.update({
            "question_type": "multiple_choice",
            "question": q.get("question", "") + "\n\n(Choose the ONE option below that is correct.)",
            "choices": wrong[:3] + [pick], "correct_answer": pick, "correct_answers": [],
        })
        return derived
    if t == "matching":
        pairs = [p for p in q.get("pairs") or [] if p.get("prompt") and p.get("answer")]
        if len(pairs) < 2:
            return None
        pair = random.choice(pairs)
        others = [str(p["answer"]) for p in pairs if _norm(p["answer"]) != _norm(pair["answer"])]
        random.shuffle(others)
        derived = dict(q)
        derived.update({
            "question_type": "multiple_choice",
            "question": f"{q.get('question', '').strip()}\n\nWhich answer goes with: {pair['prompt']}?".strip(),
            "choices": others[:3] + [str(pair["answer"])], "correct_answer": str(pair["answer"]),
            "pairs": [],
        })
        return derived
    if t == "fill_in_blank":
        return _derive_mc_from_fill_in_blank(q, all_questions, api_key)
    return None


def _derive_fill_in_blank(q):
    """Only for answers short enough to TYPE and grade exactly - a
    long sentence-length answer can't be graded fairly as free text, so those
    are left in their own format rather than converted badly."""
    t = q.get("question_type", "multiple_choice")
    if t == "multiple_choice":
        correct = str(q.get("correct_answer") or "").strip()
        if not _is_short_answer(correct) or "___" in q.get("question", ""):
            return None
        text = q.get("question", "").rstrip() + " ___"
    elif t == "matching":
        pairs = [p for p in q.get("pairs") or [] if p.get("prompt") and _is_short_answer(p.get("answer"))]
        if not pairs:
            return None
        pair = random.choice(pairs)
        correct = str(pair["answer"]).strip()
        text = f"{q.get('question', '').strip()}\n\n{pair['prompt']} \u2192 ___".strip()
    else:
        return None
    derived = dict(q)
    derived.update({
        "question_type": "fill_in_blank", "question": text,
        "blanks": [{"answers": [correct]}], "choices": [], "pairs": [],
        "correct_answer": fill_in_blank_answer_display([{"answers": [correct]}]),
    })
    derived.pop("generated_choices", None)
    return derived


def derive_for_types(question, included_types, all_questions, api_key):
    """Re-present a knowledge-family question in a format the person kept on,
    when its own type is off. Returns a transient converted copy (same id, so
    mastery still lands on the original concept), or None when the question
    already fits, can't be converted well, or isn't convertible at all (the
    caller then shows it in its own format rather than dropping it)."""
    q_type = question.get("question_type", "multiple_choice")
    if q_type in included_types or q_type not in KNOWLEDGE_FAMILY_TYPES:
        return None
    if "multiple_choice" in included_types:
        derived = _derive_mc(question, all_questions, api_key)
        if derived is not None:
            return derived
    if "fill_in_blank" in included_types:
        return _derive_fill_in_blank(question)
    return None


def format_note_for(question, derived, included_types):
    """A short on-screen note explaining why a question isn't in the format
    the person asked for (only shown when something changed)."""
    q_type = question.get("question_type", "multiple_choice")
    if q_type in included_types:
        return None
    if derived is not None:
        return f"Shown as {_TYPE_LABELS.get(derived['question_type'], derived['question_type'])} (originally {_TYPE_LABELS.get(q_type, q_type)}) so this concept isn't skipped."
    if q_type in KNOWLEDGE_FAMILY_TYPES:
        return f"Shown as {_TYPE_LABELS.get(q_type, q_type)} - it can't be turned into your selected format, and it's still worth studying."
    return None


def ensure_choices_exist(question, api_key):
    if question.get("choices"):
        return question["choices"]
    if question.get("generated_choices"):
        return question["generated_choices"]

    correct = question.get("correct_answer")
    if not correct:
        return [correct or "N/A"]

    distractors = generate_distractors(question["question"], correct, api_key)
    choices = distractors + [correct]
    question["generated_choices"] = choices
    return choices


# ---------------------------------------------------------------------------
# Question quality: self-contained wording, no length giveaways, fresh variations
# ---------------------------------------------------------------------------
_META_REF_RE = re.compile(
    r"\b(module|chapter|week|unit|lecture|section|part)\s+\d+\b"
    r"|\b(title|contents|content|agenda|outline|overview|summary|intro(duction)?|reference|references|last|first|next|previous)\s+slides?\b"
    r"|\b(on|in|from|per|by)\s+(the|this|these|those|our)\s+(\w+\s+)?(slides?|deck|lectures?|notes|handout|reading|material|materials|syllabus|textbook|powerpoint)\b"
    r"|\b(the|this|these)\s+(slides?|slide deck|lecture|lecture notes|handout|reading|course material)\b"
    r"|\bas\s+(described|laid out|shown|listed|mentioned|presented|outlined|covered|discussed)\b"
    r"|\bsays it will cover\b|\bis (covered|discussed|listed) (on|in)\b",
    re.IGNORECASE,
)


def _question_surface_text(q):
    parts = [q.get("question", "") or ""]
    parts.extend(str(c) for c in (q.get("choices") or []))
    return "\n".join(parts)


def question_issues(q):
    """Cheap local check (no API). Returns a list of issue codes:
    "meta"   - refers to slides / a module / the lecture, so it cannot stand alone
    "length" - the correct choice is clearly the longest, which gives it away"""
    issues = []
    if _META_REF_RE.search(_question_surface_text(q)):
        issues.append("meta")
    qtype = q.get("question_type")
    choices = [str(c) for c in (q.get("choices") or [])]
    if qtype == "multiple_choice" and len(choices) >= 3:
        correct = str(q.get("correct_answer") or "")
        others = [c for c in choices if c != correct]
        if correct and others:
            lc = len(correct)
            lo = [len(c) for c in others]
            if lc >= max(lo) + 6 and lc >= 1.25 * (sum(lo) / len(lo)):
                issues.append("length")
    elif qtype == "multi_select" and len(choices) >= 4:
        right = [str(c) for c in (q.get("correct_answers") or [])]
        wrong = [c for c in choices if c not in right]
        if right and wrong:
            avg_r = sum(len(c) for c in right) / len(right)
            avg_w = sum(len(c) for c in wrong) / len(wrong)
            if avg_r >= avg_w + 8 and avg_r >= 1.3 * avg_w:
                issues.append("length")
    return issues


def _shuffle_choices_in_place(q):
    if q.get("question_type") in ("multiple_choice", "multi_select") and q.get("choices"):
        ch = list(q["choices"])
        random.shuffle(ch)
        q["choices"] = ch
    return q


def _entry_from_generated(g):
    """Validate one model-written question and turn it into a saved-question dict (or None)."""
    if not isinstance(g, dict):
        return None
    text = str(g.get("question") or "").strip()
    qtype = g.get("question_type")
    if not text or qtype not in ("multiple_choice", "true_false", "multi_select", "fill_in_blank"):
        return None
    entry = {
        "id": str(uuid.uuid4()),
        "question": text,
        "question_type": qtype,
        "choices": [],
        "correct_answer": None,
        "correct_answers": [],
        "pairs": [],
        "source_image": None,
        "source_section": g.get("source_section"),
        "mastery": 0,
        "attempted": False,
    }
    if qtype == "fill_in_blank":
        blanks = normalize_blanks(g.get("blanks", []))
        if not blanks or count_blanks(text) != len(blanks) or any(not b["answers"] for b in blanks):
            return None
        entry["blanks"] = blanks
        entry["correct_answer"] = fill_in_blank_answer_display(blanks)
        return entry
    choices = [str(c).strip() for c in (g.get("choices") or []) if str(c).strip()]
    if qtype == "true_false":
        entry["choices"] = ["True", "False"]
        ans = str(g.get("correct_answer") or "").strip().lower()
        if ans not in ("true", "false"):
            return None
        entry["correct_answer"] = "True" if ans == "true" else "False"
        return entry
    if len(choices) < 3 or len(set(c.lower() for c in choices)) != len(choices):
        return None
    entry["choices"] = choices
    if qtype == "multiple_choice":
        snapped = snap_to_choice(g.get("correct_answer"), choices)
        if snapped is None:
            return None
        entry["correct_answer"] = snapped
    else:
        right = []
        for a in (g.get("correct_answers") or []):
            s = snap_to_choice(a, choices)
            if s is not None and s not in right:
                right.append(s)
        if len(right) < 2 or len(right) >= len(choices):
            return None
        entry["correct_answers"] = right
    _shuffle_choices_in_place(entry)
    return entry


_QUALITY_RULES = """RULES FOR EVERY QUESTION YOU WRITE:
1. SELF-CONTAINED. The student sees the question alone, with no slides, deck, handout or syllabus. NEVER mention "the slides", "this slide", "title slide", "contents slide", "Module 5", "Chapter 3", "Week 2", "the lecture", "the notes", "the reading", "the material", or anything about how a source is laid out or ordered. Never ask what a slide or module "says" or "covers". Ask about the SUBJECT itself and put the needed facts in the question.
2. NO LENGTH GIVEAWAY. In multiple choice and select-all questions every choice must be about the same length, the same shape and the same level of detail. The correct choice must never be the longest or the most qualified one. If the right answer needs a qualifier, give the wrong ones a similar one.
3. WRONG CHOICES MUST BE TEMPTING: real terms and ideas from the same topic that a half-prepared student could believe. Never silly or obviously unrelated.
4. Put the correct choice in a random position."""

_QUESTION_JSON_SHAPE = """Each question is one of these JSON shapes (use exactly these keys):
{"question": "...", "question_type": "multiple_choice", "choices": ["...","...","...","..."], "correct_answer": "<copied exactly from choices>"}
{"question": "...", "question_type": "true_false", "choices": ["True","False"], "correct_answer": "True"}
{"question": "...", "question_type": "multi_select", "choices": ["...","...","...","...","..."], "correct_answers": ["...","..."]}
{"question": "... ___ ... ", "question_type": "fill_in_blank", "blanks": [{"answers": ["...", "..."]}]}   (exactly three underscores per blank; the blank is a key term, value or short phrase)"""


def _call_json(client, prompt, max_tokens=6000):
    last = None
    for _ in range(2):
        try:
            response = client.messages.create(model=get_model(), max_tokens=max_tokens, json_only=True, messages=[{"role": "user", "content": prompt}])
            raw = _response_text(response).strip().replace("```json", "").replace("```", "").strip()
            return parse_claude_json(raw)
        except TimeoutError:
            raise  # it already waited minutes, so don't start over
        except Exception as e:  # malformed once is usually a fluke: retry once
            last = e
    if isinstance(last, (RuntimeError, TimeoutError)):
        raise last  # not signed in, usage limit, timeout: already worded for the student
    raise ValueError(f"The response wasn't in the expected format ({last}).")


def _describe_for_prompt(i, q):
    qtype = q.get("question_type")
    lines = [f"[{i}] type={qtype}", f"Question: {q.get('question', '')}"]
    if qtype in ("multiple_choice", "true_false"):
        lines.append("Choices: " + " | ".join(str(c) for c in q.get("choices", [])))
        lines.append(f"Correct: {q.get('correct_answer')}")
    elif qtype == "multi_select":
        lines.append("Choices: " + " | ".join(str(c) for c in q.get("choices", [])))
        lines.append("Correct: " + " | ".join(str(c) for c in q.get("correct_answers", [])))
    elif qtype == "fill_in_blank":
        lines.append("Blank answers: " + " | ".join(" / ".join(b.get("answers", [])) for b in q.get("blanks", [])))
    return "\n".join(lines)


def refine_questions(questions, api_key, which=None):
    """Rewrite the questions that have quality problems. questions: list of saved-question dicts.
    Returns {"replace": {index: new_entry}, "drop": [index, ...], "checked": n, "flagged": n}.
    A rewritten question keeps its id; ones that only make sense because of how the source deck is
    organized are dropped."""
    flagged = []
    for i, q in enumerate(questions):
        if q.get("question_type") not in ("multiple_choice", "true_false", "multi_select", "fill_in_blank"):
            continue
        iss = question_issues(q)
        if iss and (which is None or any(w in iss for w in which)):
            flagged.append((i, iss))
    result = {"replace": {}, "drop": [], "checked": len(questions), "flagged": len(flagged)}
    if not flagged or not api_key:
        return result
    client = _make_client(api_key)
    BATCH = 8

    def work(batch):
        text = "\n\n".join(_describe_for_prompt(i, questions[i]) + f"\nProblems: {', '.join(iss)}" for i, iss in batch)
        prompt = f"""Here are study questions that have problems. "meta" means the question refers to slides / a module / the lecture / the source's layout. "length" means the correct answer is clearly the longest choice.

{text}

Rewrite EACH one so the problems are gone, keeping the same underlying concept and the same correct fact:
- For "meta": rewrite it as a question about the SUBJECT itself, with any needed facts written into the question. If the question is only about how the deck or module is organized (its agenda, contents order, what the title slide says, which topics a module "covers"), it cannot be fixed: mark it dropped.
- For "length": rewrite the choices so they are the same length and level of detail, with the correct one in a random position.

{_QUALITY_RULES}

{_QUESTION_JSON_SHAPE}

Respond ONLY with JSON: {{"items": [{{"index": <the [number] above>, "drop": false, "new": {{...question as above...}}}}, {{"index": <number>, "drop": true}}]}}"""
        return _call_json(client, prompt).get("items", [])

    batches = [flagged[s:s + BATCH] for s in range(0, len(flagged), BATCH)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(lambda b: _safe(work, b), batches))
    for items in outs:
        for it in items or []:
            try:
                idx = int(it.get("index"))
            except (TypeError, ValueError):
                continue
            if idx < 0 or idx >= len(questions) or idx not in [f[0] for f in flagged]:
                continue
            if it.get("drop"):
                result["drop"].append(idx)
                continue
            entry = _entry_from_generated(it.get("new"))
            if entry is None or question_issues(entry):
                continue
            entry["id"] = questions[idx].get("id") or entry["id"]
            entry["source_section"] = questions[idx].get("source_section")
            result["replace"][idx] = entry
    return result


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return []


def generate_variations(questions, api_key, section_filter=None):
    """Write a NEW question for each source question: same underlying idea, different angle, wording,
    scenario and wrong choices, so a second pass practices the idea instead of recognizing the card.
    Returns a list of new saved-question dicts."""
    src = [q for q in questions if q.get("question_type") in ("multiple_choice", "true_false", "multi_select", "fill_in_blank")]
    if not src or not api_key:
        return []
    client = _make_client(api_key)
    BATCH = 6
    batches = [src[s:s + BATCH] for s in range(0, len(src), BATCH)]

    def work(batch):
        text = "\n\n".join(_describe_for_prompt(i + 1, q) for i, q in enumerate(batch))
        prompt = f"""A student has already studied these questions and may now recognize them by their wording and by which option looks right. Write ONE NEW question for each, testing the SAME underlying idea but from a DIFFERENT angle, so the student has to actually understand it:

{text}

Ways to change the angle (pick what fits each idea): put it in a short realistic scenario and ask which concept applies; ask for the cause, effect or consequence instead of the definition; ask which of several situations is an example, or which is NOT; ask them to tell two easily confused ideas apart; turn a definition into "what would happen if"; use true/false on a subtle claim; use a fill-in-the-blank on a key term in a fresh sentence. Do NOT reuse the original wording, the original wrong choices, or the same question type every time (mix them, mostly multiple choice). Everything stays factually consistent with the original question and its correct answer: do not add facts the original did not support. If the same source question appears more than once in the list, the new questions must test different aspects of it.

{_QUALITY_RULES}

{_QUESTION_JSON_SHAPE}

Respond ONLY with JSON: {{"items": [{{"source": <the [number] above>, "new": {{...question...}}}}, ...]}} with one item per source question."""
        return _call_json(client, prompt).get("items", [])

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(lambda b: _safe(work, b), batches))
    made = []
    for batch, items in zip(batches, outs):
        for it in items or []:
            entry = _entry_from_generated((it or {}).get("new"))
            if entry is None or question_issues(entry):
                continue
            try:
                srcq = batch[int(it.get("source")) - 1]
                entry["source_section"] = srcq.get("source_section")
                if srcq.get("_set_name"):
                    entry["_set_name"] = srcq["_set_name"]
                    entry["_src_q"] = srcq.get("question", "")
            except (TypeError, ValueError, IndexError):
                pass
            made.append(entry)
    return made


# ---------------------------------------------------------------------------
# Mixed test: fresh questions drawn from several sets, with a per-set summary
# ---------------------------------------------------------------------------
_MIX_TYPES = ("multiple_choice", "true_false", "multi_select", "fill_in_blank")


def pick_mixed_sources(data, set_names, count):
    """Choose which saved questions to base the fresh test on. Spreads the count across the chosen
    sets in proportion to their size (at least one each). If the sets hold fewer questions than the
    test needs, questions are used a second time (the writer is told to test a different aspect)."""
    pools = {}
    for n in set_names:
        qs = [q for q in data.get("sets", {}).get(n, {}).get("questions", []) if q.get("question_type") in _MIX_TYPES]
        if qs:
            pools[n] = qs
    if not pools:
        return []
    total = sum(len(v) for v in pools.values())
    quota = {n: max(1, round(count * len(v) / total)) for n, v in pools.items()}
    # trim or grow the largest quotas until the sum matches
    def over():
        return sum(quota.values()) - count
    guard = 0
    while over() != 0 and guard < 500:
        guard += 1
        names = sorted(pools, key=lambda k: quota[k], reverse=(over() > 0))
        if over() > 0:
            for n in names:
                if quota[n] > 1:
                    quota[n] -= 1
                    break
            else:
                break
        else:
            for n in sorted(pools, key=lambda k: quota[k] / len(pools[k])):
                if quota[n] < len(pools[n]) * 2:
                    quota[n] += 1
                    break
            else:
                break
    sources = []
    for n, qs in pools.items():
        order = random.sample(qs, len(qs))
        for i in range(quota[n]):
            q = dict(order[i % len(order)])
            q["_set_name"] = n
            sources.append(q)
    random.shuffle(sources)
    return sources


def mixed_given_display(q, given):
    t = q.get("question_type")
    if t == "multi_select":
        return ", ".join(given or []) if given else "(nothing selected)"
    if t == "fill_in_blank":
        return "  ".join(f"({i + 1}) {g or '(blank)'}" for i, g in enumerate(given or []))
    return str(given) if given not in (None, "") else "(no answer)"


def mixed_correct_display(q):
    t = q.get("question_type")
    if t == "multi_select":
        return ", ".join(q.get("correct_answers") or [])
    if t == "fill_in_blank":
        return fill_in_blank_answer_display(q.get("blanks") or [])
    return str(q.get("correct_answer") or "")


def mixed_check(q, payload):
    """Returns (correct, given_for_record, extra) for one answered question."""
    t = q.get("question_type")
    if t == "multi_select":
        given = [str(x) for x in (payload.get("answers") or [])]
        return answers_match_set(given, q.get("correct_answers") or []), given, {}
    if t == "fill_in_blank":
        given = [str(x) for x in (payload.get("blanks") or [])]
        ok, per, _ = check_fill_in_blank(given, q.get("blanks") or [])
        return ok, given, {"per_blank": per}
    given = str(payload.get("answer") or "")
    return normalize_answer(given) == normalize_answer(q.get("correct_answer") or ""), given, {}


def mixed_public_question(i, q):
    pub = {"index": i, "question_type": q["question_type"], "question": q["question"]}
    if q["question_type"] in ("multiple_choice", "true_false", "multi_select"):
        pub["choices"] = list(q.get("choices") or [])
    if q["question_type"] == "fill_in_blank":
        pub["blank_count"] = count_blanks(q["question"])
    return pub


def mixed_results(session):
    qs, res = session["questions"], session["results"]
    per_set = {}
    items = []
    for i, q in enumerate(qs):
        r = res.get(i)
        name = q.get("_set_name") or "Unknown set"
        s = per_set.setdefault(name, {"set_name": name, "asked": 0, "correct": 0, "missed": 0, "skipped": 0})
        if r is None:
            s["skipped"] += 1
        else:
            s["asked"] += 1
            if r["correct"]:
                s["correct"] += 1
            else:
                s["missed"] += 1
        items.append({
            "number": i + 1, "set_name": name, "question": q["question"], "question_type": q["question_type"],
            "correct": None if r is None else r["correct"],
            "your_answer": None if r is None else mixed_given_display(q, r["given"]),
            "correct_answer": mixed_correct_display(q),
            "based_on": q.get("_src_q", ""),
        })
    answered = sum(1 for r in res.values())
    right = sum(1 for r in res.values() if r["correct"])
    sets = sorted(per_set.values(), key=lambda s: (s["correct"] / s["asked"]) if s["asked"] else 2)
    for s in sets:
        s["percent"] = round(100 * s["correct"] / s["asked"]) if s["asked"] else None
    return {"total": len(qs), "answered": answered, "correct": right,
            "percent": round(100 * right / answered) if answered else 0, "sets": sets, "items": items}

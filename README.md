# recall.

A desktop study app. Give it your course material and it makes flashcards. Tell it what you want to practice and it builds you a lab.

Built with Python, Flask and pywebview. It runs as a normal Windows app and keeps your study data on your own computer. It ships empty: everything in it comes from you.

![A lab problem, solved step by step](docs/problem.png)

## What it does

- **Builds labs on request.** Describe a topic, what you find hard and how difficult it should be. Recall writes problems for it, broken into steps with hints.
- **Turns material into cards.** Add slides, PDFs, Word docs, notebooks, pasted notes or screenshots. You get a summary first, then flashcards.
- **Imports quizzes.** Paste terms from Quizlet, or a quiz with its own answer choices.
- **Tracks mastery.** Every card is Not studied, Still learning or Mastered, per set and per course.
- **Test mode.** Practice runs that don't touch your real progress.

![Library](docs/library.png)

## Labs

1. Ask for something: *"unit conversions for chemistry, including ones that take two steps"*.
2. Optionally pick a material you uploaded, so the lab follows its topics and notation.
3. Practice in **Guided** mode (one step at a time, with hints) or **Challenge** mode (just the problem and the final answer).
4. Ask for more problems, add new topics, or ask Claude about the step you're stuck on.

### Why not just trust the AI's answers?

Language models get arithmetic wrong. So Claude's draft is checked before you see it:

- When a step has a calculated answer, Claude is asked for the calculation too. Recall works it out itself, and if the two disagree the whole problem is thrown away.
- Steps with no usable answer are rejected the same way.
- Your answers are graded by ordinary code, not by AI. `36`, `4*9`, `C(9,2)` and `36 cm` can all count as the same answer.

This can't catch everything. A step about a concept has no calculation to check, so it is only as good as what Claude wrote.

## Run it

Needs Python 3.10+.

```
pip install -r requirements.txt
python desktop.py
```

AI features use your own Claude account through the Claude app or Claude Code, so there is no API key. The first time, open Settings and click **Sign in to Claude**. This is separate from being signed in to the Claude app. If it isn't found, set `RECALL_CLAUDE_PATH` to your `claude` executable. Importing and studying work without it.

Optional: LibreOffice, for old `.ppt` files.

### Build the Windows app

```
pip install pyinstaller
python -m PyInstaller Recall.spec
```

The app lands in `dist/`. Your data is saved next to it.

### Run the tests

```
pip install -r requirements-dev.txt
python -m pytest
```

They cover labs and saving, and need neither Claude nor the internet.

## How it's put together

| File | Job |
|---|---|
| `desktop.py` | Starts Flask in a thread and opens the window |
| `app.py` | HTTP routes |
| `labs.py` | Building, checking, storing and grading labs |
| `backend.py` | Storage, mastery, material parsing, Claude calls, answer matching |
| `templates/index.html` | The interface, plain HTML, CSS and JavaScript |
| `templates/labs.js` | The lab screens |
| `tests/` | Tests for labs and saving |

## Privacy

Cards, labs, progress and uploads stay in local files, which `.gitignore` keeps out of this repo. Whatever you ask Claude to work on is sent to Claude.

## Limits

- Made for Windows. A Mac build has worked, but it isn't regularly tested.
- One user, one computer. There is no sync or phone version.
- Code practice runs your Python in a separate process with a timeout and a blocklist. That is not a full sandbox, so only run code you trust.

## License

MIT

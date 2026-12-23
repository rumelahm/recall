# recall.

A desktop study app. Give it your course material and it makes flashcards. Tell it what you want to practice and it builds you a lab.

Built with Python, Flask and pywebview. It runs as a normal Windows app and keeps your library on your own computer. The AI is Claude, or an open model running on your computer. It ships empty: everything in it comes from you.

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
4. Ask for more problems, add new topics, or ask the AI about the step you're stuck on.

### Why not just trust the AI's answers?

Language models get arithmetic wrong. So the AI's draft is checked before you see it:

- When a step has a calculated answer, the AI is asked for the calculation too. Recall works it out itself, and if the two disagree the whole problem is thrown away.
- Steps with no usable answer are rejected the same way.
- Your answers are graded by ordinary code, not by AI. `36`, `4*9`, `C(9,2)` and `36 cm` can all count as the same answer.

This can't catch everything. A step about a concept has no calculation to check, so it is only as good as what the AI wrote.

## Run it

Needs Python 3.10+.

```
pip install -r requirements.txt
python desktop.py
```

AI features use your own Claude account through the Claude app or Claude Code, so there is no API key. The first time, open Settings and click **Sign in to Claude**. This is separate from being signed in to the Claude app. If it isn't found, set `RECALL_CLAUDE_PATH` to your `claude` executable. Importing and studying work without it.

Optional: LibreOffice, for old `.ppt` files.

### Use an open model instead (experimental)

You can run recall. without a Claude account, using a free open model on your own computer:

1. Install [Ollama](https://ollama.com/download) and download a model, for example `ollama pull qwen3:8b`.
2. In recall., open **Settings**, choose **Local model**, and pick it from the list.

Good to know:

- Bigger models write better problems but need more memory. Very small ones often get the format wrong.
- It's slower than Claude. After about four minutes it stops starting new problems and gives you what it has.
- Local models only read text here. PDFs and screenshots still need Claude.
- The same answer checks apply, but a weaker model makes more mistakes that a calculation can't catch.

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

They cover labs, saving and local models, and need no AI or internet.

## How it's put together

| File | Job |
|---|---|
| `desktop.py` | Starts Flask in a thread and opens the window |
| `app.py` | HTTP routes |
| `labs.py` | Building, checking, storing and grading labs |
| `backend.py` | Storage, mastery, material parsing, Claude calls, answer matching |
| `local_model.py` | Open models through Ollama |
| `templates/index.html` | The interface, plain HTML, CSS and JavaScript |
| `templates/labs.js` | The lab screens |
| `tests/` | Tests for labs and saving |

## Privacy

Cards, labs, progress and uploads stay in local files, which `.gitignore` keeps out of this repo. With Claude, whatever you ask it to work on is sent to Claude. With a local model, it stays on your computer.

## Limits

- Made for Windows. A Mac build has worked, but it isn't regularly tested.
- One user, one computer. There is no sync or phone version.
- Code practice runs your Python in a separate process with a timeout and a blocklist. That is not a full sandbox, so only run code you trust.

## License

MIT

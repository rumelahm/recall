import os
import sys
import random
import uuid
from flask import Flask, jsonify, request, render_template
from werkzeug.utils import secure_filename

import backend
import labs


def resource_path(relative_path):
    """Resolve a path that works both in normal execution and when bundled by PyInstaller."""
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


app = Flask(__name__, template_folder=resource_path("templates"))

active_sessions = {}
active_test_sessions = {}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/claude-status")
def claude_status():
    """Free, instant check (no prompt sent): is an AI set up on this computer?"""
    exe = backend.get_api_key()
    return jsonify({"found": bool(exe), "path": exe})


@app.route("/api/version")
def get_version():
    return jsonify({"version": backend.APP_VERSION})


@app.route("/api/check-claude", methods=["POST"])
def check_claude():
    """Sends one tiny real prompt to confirm Claude is signed in and answering.
    Only runs when the person clicks 'Test connection' in Settings."""
    ok, message = backend.check_claude_connection()
    return jsonify({"valid": ok, "message": message})


@app.route("/api/local-models")
def local_models():
    try:
        return jsonify({"models": backend.local_model.list_models()})
    except (RuntimeError, TimeoutError) as e:
        return jsonify({"models": [], "message": str(e)})


@app.route("/api/claude-login", methods=["POST"])
def claude_login():
    ok, message = backend.start_claude_login()
    return jsonify({"ok": ok, "message": message})


@app.route("/api/settings")
def get_ui_settings():
    return jsonify(backend.load_ui_settings())


@app.route("/api/settings", methods=["POST"])
def update_ui_settings():
    return jsonify(backend.save_ui_settings(request.json))


@app.route("/api/sets")
def get_sets():
    data = backend.load_quiz_data()
    sets = [backend.set_summary(name, sd) for name, sd in data["sets"].items()]
    return jsonify({"sets": sets})


@app.route("/api/library-items")
def get_library_items():
    """Unified sets+materials view - see unified_library_items for why a
    material with a linked set becomes one merged row instead of two."""
    course_id = request.args.get("course_id")
    data = backend.load_quiz_data()
    items = backend.unified_library_items(data, course_id)
    return jsonify({"items": items})


@app.route("/api/courses")
def get_courses():
    data = backend.load_quiz_data()
    return jsonify({"courses": backend.course_list(data)})


@app.route("/api/courses", methods=["POST"])
def create_course():
    name = (request.json.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Course name is required"}), 400

    data = backend.load_quiz_data()
    course_id = backend.create_course(data, name)
    backend.save_quiz_data(data)
    return jsonify({"ok": True, "id": course_id, "name": name})


@app.route("/api/courses/<course_id>", methods=["PUT"])
def rename_course_route(course_id):
    new_name = (request.json.get("name") or "").strip()
    if not new_name:
        return jsonify({"error": "Course name is required"}), 400

    data = backend.load_quiz_data()
    # Uncategorized is a valid rename target even though it has no real
    # entry in data["courses"] - rename_course handles turning it into a
    # real course for the first time (see its docstring). Any other id
    # must already exist.
    if course_id != backend.UNCATEGORIZED_ID and course_id not in data["courses"]:
        return jsonify({"error": "Course not found"}), 404

    resulting_id = backend.rename_course(data, course_id, new_name)
    backend.save_quiz_data(data)
    return jsonify({"ok": True, "id": resulting_id})


@app.route("/api/courses/<course_id>", methods=["DELETE"])
def delete_course_route(course_id):
    """Deletes the course AND every set inside it. The frontend is responsible for
    warning the user first - this endpoint does not ask for confirmation again."""
    data = backend.load_quiz_data()
    if course_id != backend.UNCATEGORIZED_ID and course_id not in data["courses"]:
        return jsonify({"error": "Course not found"}), 404

    backend.delete_course(data, course_id)
    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/sets/<set_name>/move", methods=["POST"])
def move_set(set_name):
    course_id = request.json.get("course_id", backend.UNCATEGORIZED_ID)
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404
    if course_id != backend.UNCATEGORIZED_ID and course_id not in data["courses"]:
        return jsonify({"error": "Course not found"}), 404

    backend.move_set_to_course(data, set_name, course_id)
    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/sets/reorder", methods=["POST"])
def reorder_sets():
    body = request.json
    ordered_names = body.get("order", [])

    data = backend.load_quiz_data()
    existing_names = set(data["sets"].keys())

    # Only accept names that actually exist; anything missing from the request
    # (shouldn't happen, but be defensive) is appended at the end in its old order.
    valid_ordered = [name for name in ordered_names if name in existing_names]
    remaining = [name for name in data["sets"].keys() if name not in valid_ordered]
    final_order = valid_ordered + remaining

    data["sets"] = {name: data["sets"][name] for name in final_order}
    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/process", methods=["POST"])
def process_screenshots():
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    data = backend.load_quiz_data()
    unprocessed = backend.get_unprocessed_screenshots(data["processed_files"])

    if not unprocessed:
        return jsonify({"extracted": [], "message": "No new screenshots found."})

    extracted_items = []
    existing_set_names = list(data["sets"].keys())

    for filename in unprocessed:
        full_path = os.path.join(backend.SCREENSHOTS_DIR, filename)
        try:
            result = backend.extract_quiz_from_image(full_path, api_key)
            result["source_image"] = filename

            suggested_name = backend.find_similar_set_name(result.get("set_name", ""), existing_set_names)
            if suggested_name:
                result["similar_existing_set"] = suggested_name

            extracted_items.append(result)
        except Exception as e:
            extracted_items.append({
                "source_image": filename,
                "error": str(e),
                "question": "",
                "set_name": "Unsorted",
                "question_type": "multiple_choice",
                "choices": [],
                "correct_answer": None,
            })

    for filename in unprocessed:
        if filename not in data["processed_files"]:
            data["processed_files"].append(filename)
    backend.save_quiz_data(data)

    return jsonify({"extracted": extracted_items})


@app.route("/api/process-uploads", methods=["POST"])
def process_uploaded_screenshots():
    """Extract cards from screenshots the person dropped/pasted into the app (base64 data URLs)."""
    import base64, tempfile
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    files = (request.json or {}).get("files", [])
    if not files:
        return jsonify({"extracted": [], "message": "No images were uploaded."})

    existing_set_names = list(backend.load_quiz_data()["sets"].keys())
    extracted_items = []
    for f in files:
        name = os.path.basename(f.get("name") or "screenshot.png")
        try:
            data_url = f.get("data", "")
            header, _, payload = data_url.partition(",")
            ext = ".png"
            for mime, e in (("image/jpeg", ".jpg"), ("image/webp", ".webp"), ("image/gif", ".gif"), ("image/png", ".png")):
                if mime in header:
                    ext = e
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(base64.b64decode(payload))
                tmp_path = tmp.name
            try:
                result = backend.extract_quiz_from_image(tmp_path, api_key)
            finally:
                os.unlink(tmp_path)
            result["source_image"] = name
            suggested_name = backend.find_similar_set_name(result.get("set_name", ""), existing_set_names)
            if suggested_name:
                result["similar_existing_set"] = suggested_name
            extracted_items.append(result)
        except Exception as e:
            extracted_items.append({
                "source_image": name, "error": str(e), "question": "", "set_name": "Unsorted",
                "question_type": "multiple_choice", "choices": [], "correct_answer": None,
            })
    return jsonify({"extracted": extracted_items})


# ---------------- Labs: practice the student asks for (see labs.py) ----------------

NO_CLAUDE = "Couldn't find Claude on this computer. Install the Claude app and sign in."


@app.route("/labs.js")
def labs_js():
    with open(resource_path(os.path.join("templates", "labs.js")), encoding="utf-8") as fh:
        return app.response_class(fh.read(), mimetype="application/javascript")


def _lab_source(data, material_id):
    """(text, title) of the uploaded material a lab should follow, or two empty strings."""
    material = data.get("materials", {}).get(material_id) if material_id else None
    if not material:
        return "", ""
    text = "\n\n".join(x for x in (material.get("summary_markdown"), material.get("raw_extracted_text")) if x)
    return text, material.get("title", "")


def _lab_or_404(lab_id):
    data = backend.load_quiz_data()
    lab = labs.all_labs(data).get(lab_id)
    return data, lab, (None if lab else (jsonify({"error": "That lab no longer exists."}), 404))


def _problem_or_404(lab_id, problem_id):
    data, lab, missing = _lab_or_404(lab_id)
    if missing:
        return data, lab, None, None, missing
    topic, problem = labs.find_problem(lab, problem_id)
    return data, lab, topic, problem, (None if problem else (jsonify({"error": "That problem no longer exists."}), 404))


def _step_of(problem, body):
    i = body.get("step")
    return problem["steps"][i] if isinstance(i, int) and 0 <= i < len(problem["steps"]) else None


@app.route("/api/labs")
def list_labs():
    found = labs.all_labs(backend.load_quiz_data())
    items = [labs.summary(i, lab) for i, lab in found.items()]
    return jsonify({"labs": sorted(items, key=lambda x: x["created_at"], reverse=True)})


@app.route("/api/labs", methods=["POST"])
def create_lab():
    body = request.json or {}
    if not backend.get_api_key():
        return jsonify({"error": NO_CLAUDE}), 400
    source, title = _lab_source(backend.load_quiz_data(), body.get("material_id"))
    try:
        lab = labs.build_lab(body.get("request"), backend._make_client(), source, title)
    except labs.LabError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    data = backend.load_quiz_data()  # reload: building takes a while and other things may have been saved
    lab_id = labs.save_lab(data, lab)
    backend.save_quiz_data(data)
    return jsonify({"id": lab_id})


@app.route("/api/lab-progress")
def lab_progress():
    return jsonify(labs.progress)


@app.route("/api/labs/<lab_id>")
def get_lab(lab_id):
    _, lab, missing = _lab_or_404(lab_id)
    return missing or jsonify(labs.lab_view(lab_id, lab))


@app.route("/api/labs/<lab_id>", methods=["DELETE"])
def delete_lab(lab_id):
    data, _, missing = _lab_or_404(lab_id)
    if missing:
        return missing
    del labs.all_labs(data)[lab_id]
    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/labs/<lab_id>/topics", methods=["POST"])
def add_lab_topics(lab_id):
    """Grow a lab from a follow-up request."""
    _, lab, missing = _lab_or_404(lab_id)
    if missing:
        return missing
    if not backend.get_api_key():
        return jsonify({"error": NO_CLAUDE}), 400
    try:
        topics = labs.extra_topics(lab, (request.json or {}).get("request"), backend._make_client())
    except labs.LabError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    data, lab, missing = _lab_or_404(lab_id)
    if missing:
        return missing
    lab["topics"].extend(topics)
    backend.save_quiz_data(data)
    return jsonify({"added": len(topics)})


@app.route("/api/labs/<lab_id>/topics/<topic_id>/more", methods=["POST"])
def more_lab_problems(lab_id, topic_id):
    _, lab, missing = _lab_or_404(lab_id)
    if missing:
        return missing
    topic = labs.find_topic(lab, topic_id)
    if not topic:
        return jsonify({"error": "That topic no longer exists."}), 404
    if not backend.get_api_key():
        return jsonify({"error": NO_CLAUDE}), 400
    try:
        problems = labs.write_problems(lab["request"], topic, "", backend._make_client(),
                                       existing=[p for t in lab["topics"] for p in t["problems"]])
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    if not problems:
        return jsonify({"error": "No new problems this time. They repeated ones you have or failed the answer check. Try again."}), 400
    data, lab, missing = _lab_or_404(lab_id)
    if missing:
        return missing
    labs.find_topic(lab, topic_id)["problems"].extend(problems)
    backend.save_quiz_data(data)
    return jsonify({"added": len(problems)})


@app.route("/api/labs/<lab_id>/problems/<problem_id>")
def get_lab_problem(lab_id, problem_id):
    _, _, topic, problem, missing = _problem_or_404(lab_id, problem_id)
    return missing or jsonify(labs.problem_view(topic, problem))


@app.route("/api/labs/<lab_id>/problems/<problem_id>/check", methods=["POST"])
def check_lab_step(lab_id, problem_id):
    _, _, _, problem, missing = _problem_or_404(lab_id, problem_id)
    if missing:
        return missing
    body = request.json or {}
    step = _step_of(problem, body)
    if not step:
        return jsonify({"error": "Unknown step."}), 400
    right = labs.check_step(step, body.get("given"))
    return jsonify({"correct": right, **({"answer": labs.answer_text(step), "why": step["why"]} if right else {})})


@app.route("/api/labs/<lab_id>/problems/<problem_id>/hint", methods=["POST"])
def hint_lab_step(lab_id, problem_id):
    _, _, _, problem, missing = _problem_or_404(lab_id, problem_id)
    if missing:
        return missing
    step = _step_of(problem, request.json or {})
    return jsonify({"hint": step["hint"]}) if step else (jsonify({"error": "Unknown step."}), 400)


@app.route("/api/labs/<lab_id>/problems/<problem_id>/reveal", methods=["POST"])
def reveal_lab_step(lab_id, problem_id):
    _, _, _, problem, missing = _problem_or_404(lab_id, problem_id)
    if missing:
        return missing
    step = _step_of(problem, request.json or {})
    if not step:
        return jsonify({"error": "Unknown step."}), 400
    return jsonify({"answer": labs.answer_text(step), "why": step["why"]})


@app.route("/api/labs/<lab_id>/problems/<problem_id>/finish", methods=["POST"])
def finish_lab_problem(lab_id, problem_id):
    """Record a solved problem and return the worked solution."""
    data, lab, _, problem, missing = _problem_or_404(lab_id, problem_id)
    if missing:
        return missing
    body = request.json or {}
    if body.get("solved"):
        labs.record(lab, problem_id, body.get("mode"), bool(body.get("helped")))
        backend.save_quiz_data(data)
    return jsonify({"solution": problem["solution"]})


@app.route("/api/labs/<lab_id>/problems/<problem_id>/ask", methods=["POST"])
def ask_lab_tutor(lab_id, problem_id):
    _, _, topic, problem, missing = _problem_or_404(lab_id, problem_id)
    if missing:
        return missing
    body = request.json or {}
    question = str(body.get("question") or "").strip()[:2000]
    if not question:
        return jsonify({"error": "Type a question first."}), 400
    if not backend.get_api_key():
        return jsonify({"error": NO_CLAUDE}), 400
    step = body.get("step") if isinstance(body.get("step"), int) else 0
    prompt = labs.tutor_prompt(topic, problem, step, body.get("given"), body.get("history"), question)
    try:
        reply = backend._make_client().messages.create(
            model=backend.get_model(), max_tokens=1000, messages=[{"role": "user", "content": prompt}])
        return jsonify({"answer": backend._response_text(reply).strip()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/import-quiz", methods=["POST"])
def import_quiz():
    """Turn a pasted quiz (with its own answer choices) into cards for review. No AI call needed."""
    body = request.json or {}
    set_name = (body.get("set_name") or "Unsorted").strip() or "Unsorted"
    cards = backend.parse_quiz_paste(body.get("text", ""))
    if not cards:
        return jsonify({"extracted": [], "message": "No questions found. Paste the quiz text including the 'Question 1' lines and the Selected / Unselected markers."})
    similar = backend.find_similar_set_name(set_name, list(backend.load_quiz_data()["sets"].keys()))
    for c in cards:
        c["set_name"] = set_name
        c["source_image"] = "Pasted quiz"
        if similar and similar != set_name:
            c["similar_existing_set"] = similar
    return jsonify({"extracted": cards})


@app.route("/api/import-text", methods=["POST"])
def import_text():
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    body = request.json
    raw_text = body.get("text", "")
    set_name = (body.get("set_name") or "Unsorted").strip() or "Unsorted"
    term_delimiter = body.get("term_delimiter", "tab")
    row_delimiter = body.get("row_delimiter", "newline")

    parsed = backend.parse_text_import(raw_text, term_delimiter, row_delimiter)
    if not parsed:
        return jsonify({"extracted": [], "message": "No valid rows found. Check your delimiters and try again."})

    try:
        choice_lists = backend.generate_distractors_batch(parsed, api_key)
    except Exception as e:
        return jsonify({"error": f"Failed to generate answer choices: {e}"}), 500

    extracted_items = []
    for item, choices in zip(parsed, choice_lists):
        extracted_items.append({
            "set_name": set_name,
            "question": item["question"],
            "question_type": "multiple_choice",
            "choices": choices,
            "correct_answer": item["correct_answer"],
            "pairs": [],
            "source_image": None,
        })

    return jsonify({"extracted": extracted_items})


# ---------------- Material ingestion (summarize -> flashcards) ----------------

MATERIAL_UPLOADS_DIR = os.path.join(backend.BASE_DIR, "material_uploads")
ALLOWED_MATERIAL_EXTENSIONS = {".pdf", ".docx", ".pptx", ".ppt", ".ipynb", ".png", ".jpg", ".jpeg"}


@app.route("/api/materials")
def get_materials():
    course_id = request.args.get("course_id")
    data = backend.load_quiz_data()
    return jsonify({"materials": backend.material_list(data, course_id)})


@app.route("/api/materials/<material_id>/summary")
def get_material_summary(material_id):
    """Lightweight fetch of just one material's title+summary - used to show
    a reference panel during a study session without pulling the whole
    materials list (which grows over time) just to find one entry."""
    data = backend.load_quiz_data()
    material = data["materials"].get(material_id)
    if not material:
        return jsonify({"error": "Material not found"}), 404
    return jsonify({"title": material["title"], "summary_markdown": material["summary_markdown"]})


@app.route("/api/materials/<material_id>/coverage")
def get_material_term_coverage(material_id):
    """Which key terms from a material's summary does its flashcard set
    actually mention? Lets a person see gaps instead of trusting that a
    capped, consolidated set covered everything."""
    data = backend.load_quiz_data()
    if material_id not in data["materials"]:
        return jsonify({"error": "Material not found"}), 404
    return jsonify({"coverage": backend.term_coverage(data, material_id)})


@app.route("/api/materials/<material_id>/section-status")
def get_material_section_status(material_id):
    """Per-section status for the module list on the material detail page:
    how many flashcards exist for each section (via source_section
    tracking) and whether a walkthrough has been generated for it - keyed
    by material_id rather than set_name so this works even before any
    flashcard set exists yet (the exact case per-section generation is
    for: building up coverage one module at a time from nothing)."""
    data = backend.load_quiz_data()
    material = data["materials"].get(material_id)
    if not material:
        return jsonify({"error": "Material not found"}), 404

    flashcard_counts = {}
    if material.get("linked_set_name"):
        flashcard_counts = backend.section_flashcard_counts(data, material["linked_set_name"])

    walkthroughs = backend.get_walkthroughs_for_material(data, material_id)
    walkthrough_by_title = {w.get("title"): backend.walkthrough_public_view(w) for w in walkthroughs}

    return jsonify({
        "sections": [
            {
                "title": s,
                "flashcard_count": flashcard_counts.get(s, 0),
                "walkthrough": walkthrough_by_title.get(s),
            }
            for s in material.get("sections", [])
        ],
        "linked_set_name": material.get("linked_set_name"),
    })


@app.route("/api/materials/summarize", methods=["POST"])
def summarize_material_route():
    """Accepts either a multipart file upload (field name 'file') or a JSON body
    with 'raw_text' - exactly one is expected. Reads it, produces a summary, and
    returns it WITHOUT saving yet, so the person can review/discard before it's
    persisted (matches the review-before-save pattern the rest of the app uses)."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    file_path = None
    raw_text = None
    source_type = None

    if "file" in request.files and request.files["file"].filename:
        uploaded = request.files["file"]
        filename = secure_filename(uploaded.filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ALLOWED_MATERIAL_EXTENSIONS:
            return jsonify({"error": f"Unsupported file type: {ext}. Try PDF, DOCX, PPT, PPTX, IPYNB, PNG, or JPG."}), 400

        os.makedirs(MATERIAL_UPLOADS_DIR, exist_ok=True)
        file_path = os.path.join(MATERIAL_UPLOADS_DIR, f"{uuid.uuid4()}{ext}")
        uploaded.save(file_path)
        source_type = {".pdf": "pdf", ".docx": "docx", ".pptx": "pptx", ".ppt": "pptx", ".ipynb": "notebook", ".png": "image", ".jpg": "image", ".jpeg": "image"}.get(ext, "file")
    else:
        # The frontend always posts this route as multipart form data (required
        # for the file-upload branch above), so pasted text arrives as a form
        # field too, not JSON - keeping both paths on the same request format
        # avoids having to branch on content type here.
        raw_text = request.form.get("raw_text", "")
        if not raw_text.strip():
            return jsonify({"error": "Provide a file or paste some text."}), 400
        source_type = "text"

    try:
        result = backend.summarize_material(file_path, raw_text, api_key)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        # The uploaded file was only needed to reach Claude - once summarized,
        # the summary itself is what gets persisted, not the original file.
        if file_path and os.path.exists(file_path):
            os.remove(file_path)

    return jsonify({
        "suggested_title": result["suggested_title"],
        "summary_markdown": result["summary_markdown"],
        "source_type": source_type,
        "raw_extracted_text": result.get("raw_extracted_text"),
        "sections": result.get("sections", []),
    })


@app.route("/api/materials", methods=["POST"])
def save_material():
    """Persist a summary the person has reviewed (and possibly edited)."""
    body = request.json
    title = (body.get("title") or "").strip()
    course_id = body.get("course_id", backend.UNCATEGORIZED_ID)
    source_type = body.get("source_type", "text")
    summary_markdown = body.get("summary_markdown", "")
    raw_extracted_text = body.get("raw_extracted_text")
    sections = body.get("sections") or None

    if not title:
        return jsonify({"error": "Title is required"}), 400
    if not summary_markdown.strip():
        return jsonify({"error": "Summary cannot be empty"}), 400

    data = backend.load_quiz_data()
    if course_id != backend.UNCATEGORIZED_ID and course_id not in data["courses"]:
        return jsonify({"error": "Course not found"}), 404

    material_id = backend.create_material(data, title, course_id, source_type, summary_markdown, raw_extracted_text, sections)
    backend.save_quiz_data(data)
    return jsonify({"ok": True, "id": material_id})


@app.route("/api/materials/<material_id>", methods=["DELETE"])
def delete_material_route(material_id):
    data = backend.load_quiz_data()
    backend.delete_material(data, material_id)
    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/materials/<material_id>/move", methods=["POST"])
def move_material_route(material_id):
    """Reassign a material to a different course folder. Only touches the
    material's own course - any set already generated/linked from it keeps
    its own course independently, same as sets and their materials already
    aren't coupled elsewhere (deleting a material doesn't delete its linked
    set, for the same reason)."""
    course_id = request.json.get("course_id", backend.UNCATEGORIZED_ID)
    data = backend.load_quiz_data()
    if material_id not in data["materials"]:
        return jsonify({"error": "Material not found"}), 404
    if course_id != backend.UNCATEGORIZED_ID and course_id not in data["courses"]:
        return jsonify({"error": "Course not found"}), 404

    backend.move_material_to_course(data, material_id, course_id)
    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/materials/<material_id>/generate-flashcards", methods=["POST"])
def generate_flashcards_route(material_id):
    """Generate a flashcard review queue FROM an already-saved material's summary.
    Returns the extracted questions for review, same shape as screenshot/text
    import - saving happens through the existing /api/save-reviewed endpoint,
    with the material then linked to whatever set name was used."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    include_discrete_math = bool((request.json or {}).get("include_discrete_math", False))

    data = backend.load_quiz_data()
    material = data["materials"].get(material_id)
    if not material:
        return jsonify({"error": "Material not found"}), 404

    try:
        extracted = backend.generate_flashcards_from_summary(
            material["summary_markdown"], material["title"], api_key,
            include_discrete_math=include_discrete_math,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"extracted": extracted, "material_id": material_id, "course_id": material["course"]})


@app.route("/api/materials/<material_id>/sections/<path:section_title>/generate-flashcards", methods=["POST"])
def generate_flashcards_for_section_route(material_id, section_title):
    """Generate flashcards for ONE section of a material only - the
    module-by-module counterpart to generate_flashcards_route above, for
    a person who wants to build up coverage one topic at a time rather
    than all sections in one sweep. Same review-before-save flow as the
    full-material version: returns extracted questions for review, saved
    through the existing /api/save-reviewed endpoint.
    section_title is URL-decoded automatically by Flask's <path:> converter
    (path, not string, since a section title may itself contain a "/")."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    include_discrete_math = bool((request.json or {}).get("include_discrete_math", False))

    data = backend.load_quiz_data()
    material = data["materials"].get(material_id)
    if not material:
        return jsonify({"error": "Material not found"}), 404

    try:
        extracted = backend.generate_flashcards_for_one_section(
            material["summary_markdown"], section_title, material["title"], api_key,
            include_discrete_math=include_discrete_math,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"extracted": extracted, "material_id": material_id, "course_id": material["course"]})


@app.route("/api/materials/<material_id>/link-set", methods=["POST"])
def link_material_set_route(material_id):
    """Called after a flashcard set generated from this material is saved,
    so the material page can show/link to the resulting set."""
    set_name = request.json.get("set_name")
    data = backend.load_quiz_data()
    backend.link_material_to_set(data, material_id, set_name)
    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/materials/<material_id>/generate-code-practice", methods=["POST"])
def generate_code_practice_route(material_id):
    """Generate and verify code-practice problems from a material's stored
    raw notebook content (only available for materials with
    raw_extracted_text - currently .ipynb sources). Returns the extracted
    problems for review, same pattern as flashcard generation - saving
    happens through the existing /api/save-reviewed endpoint, which lands
    them in a real set (course folder, progress tracking, study/test
    pooling included) as question_type "code_practice", rather than a
    separate practice-only page outside the normal study flow."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    data = backend.load_quiz_data()
    material = data["materials"].get(material_id)
    if not material:
        return jsonify({"error": "Material not found"}), 404

    raw_text = material.get("raw_extracted_text")
    if not raw_text:
        return jsonify({"error": "This material has no stored notebook content to generate practice problems from."}), 400

    try:
        extracted = backend.generate_code_practice_from_notebook(raw_text, material["title"], api_key)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if not extracted:
        return jsonify({"error": "No verified practice problems could be generated from this notebook."}), 400

    return jsonify({"extracted": extracted, "material_id": material_id, "course_id": material["course"]})


@app.route("/api/materials/<material_id>/generate-walkthroughs", methods=["POST"])
def generate_walkthroughs_route(material_id):
    """Generate guided, step-by-step walkthroughs (one per detected section)
    from a material's summary, and save them immediately - unlike flashcard/
    code-practice generation, a walkthrough tracks live progress (current
    step, completed) from the moment it exists, so there's no separate
    review-then-save step; regenerating replaces any previous walkthroughs
    for this material outright (save_walkthroughs_for_material overwrites).
    Returns the saved walkthroughs (without exposing expected_answer values
    up front, so the frontend can't accidentally reveal them before the
    person answers) plus their count for a confirmation message."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    data = backend.load_quiz_data()
    material = data["materials"].get(material_id)
    if not material:
        return jsonify({"error": "Material not found"}), 404

    try:
        walkthroughs = backend.generate_walkthroughs_for_material(
            material["summary_markdown"], material["title"], api_key,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if not walkthroughs:
        return jsonify({"error": "No walkthroughs could be generated from this material."}), 400

    backend.save_walkthroughs_for_material(data, material_id, walkthroughs)
    backend.save_quiz_data(data)

    return jsonify({
        "ok": True,
        "material_id": material_id,
        "count": len(walkthroughs),
        "walkthroughs": [backend.walkthrough_public_view(w) for w in walkthroughs],
    })


@app.route("/api/materials/<material_id>/sections/<path:section_title>/generate-walkthrough", methods=["POST"])
def generate_walkthrough_for_section_route(material_id, section_title):
    """Generate a walkthrough for ONE section only - the module-by-module
    counterpart to generate_walkthroughs_route above. Uses
    save_walkthrough_for_one_section (merge/replace-in-place), NOT
    save_walkthroughs_for_material (full overwrite), so generating or
    regenerating one section never disturbs any other section's already-
    generated walkthrough or a student's progress on it."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    data = backend.load_quiz_data()
    material = data["materials"].get(material_id)
    if not material:
        return jsonify({"error": "Material not found"}), 404

    try:
        walkthrough = backend.generate_walkthrough_for_one_section(
            material["summary_markdown"], section_title, material["title"], api_key,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    backend.save_walkthrough_for_one_section(data, material_id, walkthrough)
    backend.save_quiz_data(data)

    return jsonify({
        "ok": True,
        "material_id": material_id,
        "walkthrough": backend.walkthrough_public_view(walkthrough),
    })


@app.route("/api/materials/<material_id>/walkthroughs")
def list_walkthroughs_route(material_id):
    """List a material's walkthroughs (title + progress only, no answers) -
    used to show a topic picker before starting one."""
    data = backend.load_quiz_data()
    if material_id not in data["materials"]:
        return jsonify({"error": "Material not found"}), 404

    walkthroughs = backend.get_walkthroughs_for_material(data, material_id)
    return jsonify({
        "walkthroughs": [backend.walkthrough_public_view(w) for w in walkthroughs],
    })


@app.route("/api/walkthroughs")
def list_all_walkthroughs_route():
    """List every material that has generated walkthroughs, across the
    whole app - backs the Guided Learning sidebar page, same role
    /api/library-items plays for flashcard sets."""
    data = backend.load_quiz_data()
    return jsonify({"materials": backend.all_materials_with_walkthroughs(data)})


@app.route("/api/materials/<material_id>/walkthroughs/<int:index>")
def get_walkthrough_route(material_id, index):
    """Fetch one walkthrough to study. Returns the current step's prompt
    only - never expected_answer values for steps not yet reached/graded,
    so the answer can't be read from the network response before the
    person submits their own attempt."""
    data = backend.load_quiz_data()
    walkthrough = backend.get_walkthrough(data, material_id, index)
    if walkthrough is None:
        return jsonify({"error": "Walkthrough not found"}), 404

    return jsonify(backend.walkthrough_study_view(walkthrough))


@app.route("/api/materials/<material_id>/walkthroughs/<int:index>/answer-step", methods=["POST"])
def answer_walkthrough_step_route(material_id, index):
    """Grade one guided-step answer. Deterministic comparison only (see
    grade_walkthrough_step) - never an API call to decide correctness.
    Grades against get_active_guided_step - the SAME variant the study
    view most recently showed (original on a first attempt, a
    retry_variant on a subsequent one) - never the base step directly,
    since a student on a retry is answering a different problem instance
    than the original and must be graded against that instance's own
    expected_answer, not the first one's.
    Advances current_step on a correct answer; stays on the same step
    (so the person sees the explanation and can retry, now against a
    fresh variant) on a wrong one."""
    data = backend.load_quiz_data()
    walkthrough = backend.get_walkthrough(data, material_id, index)
    if walkthrough is None:
        return jsonify({"error": "Walkthrough not found"}), 404

    given_answer = (request.json or {}).get("answer", "")
    hint_used = bool((request.json or {}).get("hint_used", False))
    active_step = backend.get_active_guided_step(walkthrough)

    if active_step is None:
        return jsonify({"error": "No guided step at this position - the walkthrough may already be past its guided steps."}), 400

    is_correct = backend.grade_walkthrough_step(active_step.get("expected_answer", ""), given_answer)
    backend.advance_walkthrough_step(walkthrough, is_correct, hint_used=hint_used)
    backend.save_quiz_data(data)

    return jsonify({
        "correct": is_correct,
        "explanation": active_step.get("explanation", ""),
        "correct_answer_display": active_step.get("expected_answer", ""),
        **backend.walkthrough_study_view(walkthrough),
    })


@app.route("/api/materials/<material_id>/walkthroughs/<int:index>/skip-step", methods=["POST"])
def skip_walkthrough_step_route(material_id, index):
    """Skip the current guided step without grading it - for a student
    confident on this particular step who'd rather spend time on the
    ones they're actually unsure about. Only valid while on a guided
    step (not the check_question, which is the mastery gate and isn't
    skippable - skipping every step and passing an unskippable check is
    still a genuine demonstration of the skill)."""
    data = backend.load_quiz_data()
    walkthrough = backend.get_walkthrough(data, material_id, index)
    if walkthrough is None:
        return jsonify({"error": "Walkthrough not found"}), 404

    active_step = backend.get_active_guided_step(walkthrough)
    if active_step is None:
        return jsonify({"error": "No guided step at this position to skip - the walkthrough may already be past its guided steps."}), 400

    backend.skip_walkthrough_step(walkthrough)
    backend.save_quiz_data(data)

    return jsonify(backend.walkthrough_study_view(walkthrough))


@app.route("/api/materials/<material_id>/walkthroughs/<int:index>/answer-check", methods=["POST"])
def answer_walkthrough_check_route(material_id, index):
    """Grade the check_question - the mastery gate at the end of a
    walkthrough. Grades against get_active_check_question (original or a
    retry_variant, same reasoning as answer_walkthrough_step_route above).
    Marks the walkthrough completed on a correct answer; a wrong answer
    leaves it not-completed and bumps check_attempts so the NEXT attempt
    is a different variant (matches how a flashcard resets to
    not-mastered on a wrong answer rather than silently passing anyway,
    extended with retry variety instead of repeating the same problem).
    Once check_attempts reaches the remediation threshold, "suggest_review"
    comes back true - the frontend's cue to point the student back at the
    explanation/worked_example rather than only offering yet another
    variant of the same final check."""
    data = backend.load_quiz_data()
    walkthrough = backend.get_walkthrough(data, material_id, index)
    if walkthrough is None:
        return jsonify({"error": "Walkthrough not found"}), 404

    given_answer = (request.json or {}).get("answer", "")
    active_check = backend.get_active_check_question(walkthrough)
    is_correct = backend.grade_walkthrough_step(active_check.get("expected_answer", ""), given_answer)

    if is_correct:
        backend.mark_walkthrough_completed(walkthrough)
    else:
        walkthrough["check_attempts"] = walkthrough.get("check_attempts", 0) + 1
    backend.save_quiz_data(data)

    next_check = backend.get_active_check_question(walkthrough) if not is_correct else None

    return jsonify({
        "correct": is_correct,
        "explanation": active_check.get("explanation", ""),
        "correct_answer_display": active_check.get("expected_answer", ""),
        "completed": walkthrough.get("completed", False),
        "next_check_question": {"prompt": next_check.get("prompt", "")} if next_check else None,
        "suggest_review": (not is_correct) and backend.needs_remediation(walkthrough),
    })


@app.route("/api/materials/<material_id>/walkthroughs/<int:index>/practice-more", methods=["POST"])
def practice_more_walkthrough_route(material_id, index):
    """"Practice More" - generate a fresh batch of practice questions of
    the same skill and append them to this walkthrough's guided_steps,
    then drop the student right into the first new one. Typically called
    after completing a walkthrough (wants more reps of a skill they just
    passed the check on), but works from any state - the new steps are
    appended after whatever's already there either way."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    data = backend.load_quiz_data()
    walkthrough = backend.get_walkthrough(data, material_id, index)
    if walkthrough is None:
        return jsonify({"error": "Walkthrough not found"}), 404
    material = data["materials"].get(material_id)
    material_title = material["title"] if material else walkthrough.get("title", "")

    try:
        backend.add_more_practice_to_walkthrough(walkthrough, material_title, api_key)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    backend.save_quiz_data(data)
    return jsonify(backend.walkthrough_study_view(walkthrough))


@app.route("/api/save-reviewed", methods=["POST"])
def save_reviewed():
    reviewed = request.json.get("questions", [])
    # Which course folder new sets created by this save should land in. Only applies
    # to sets that don't already exist - an existing set keeps its current course
    # even if you're adding more questions to it from a different review session.
    course_id = request.json.get("course_id", backend.UNCATEGORIZED_ID)
    data = backend.load_quiz_data()

    saved_count = 0
    skipped_duplicates = []
    skipped_invalid = []

    for q in reviewed:
        if not q.get("include", True):
            continue
        set_name = q.get("set_name", "Unsorted") or "Unsorted"
        question_text = q.get("question", "")

        # Check if this question already exists in the target set (by normalized text match)
        existing_questions = data["sets"].get(set_name, {}).get("questions", [])
        normalized_new = backend.normalize_question_text(question_text)
        is_duplicate = any(
            backend.normalize_question_text(eq.get("question", "")) == normalized_new
            for eq in existing_questions
        )

        if is_duplicate:
            skipped_duplicates.append(question_text)
            continue

        entry = {
            "id": str(uuid.uuid4()),
            "question": question_text,
            "question_type": q.get("question_type", "multiple_choice"),
            "choices": q.get("choices", []),
            "correct_answer": q.get("correct_answer") or None,
            "correct_answers": q.get("correct_answers", []),
            "pairs": q.get("pairs", []),
            "source_image": q.get("source_image"),
            "source_section": q.get("source_section"),
            "mastery": 0,
            "attempted": False,
        }
        if entry["question_type"] == "symbolic_translation":
            entry["correct_tokens"] = q.get("correct_tokens", [])
        elif entry["question_type"] == "truth_table":
            entry["expr_tokens"] = q.get("expr_tokens", [])
        elif entry["question_type"] == "fill_in_blank":
            # The review screen lets the person edit the sentence and the
            # answers separately, so re-check that the ___ count still
            # matches the answer count - a mismatch would make the question
            # ungradable, so it's reported back instead of saved.
            blanks = backend.normalize_blanks(q.get("blanks", []))
            if not blanks or backend.count_blanks(question_text) != len(blanks) or any(not b["answers"] for b in blanks):
                skipped_invalid.append(question_text)
                continue
            entry["blanks"] = blanks
            entry["choices"] = []
            entry["correct_answer"] = backend.fill_in_blank_answer_display(blanks)
        elif entry["question_type"] == "multiple_choice" and entry["choices"]:
            # Re-snap on save too: the correct-answer field is free text on
            # the review screen, so an edited answer that's a near-copy of a
            # choice gets stored as that choice's exact text.
            snapped = backend.snap_to_choice(entry["correct_answer"], entry["choices"])
            if snapped is not None:
                entry["correct_answer"] = snapped
        elif entry["question_type"] == "code_practice":
            entry["title"] = q.get("title", "Practice problem")
            entry["setup_code"] = q.get("setup_code", "")
            entry["starter_code"] = q.get("starter_code", "")
            entry["reference_solution"] = q.get("reference_solution", "")
            entry["expected_stdout"] = q.get("expected_stdout", "")
        if set_name not in data["sets"]:
            data["sets"][set_name] = {"questions": [], "course": course_id}
        elif course_id != backend.UNCATEGORIZED_ID:
            # The dropdown's course selection is an explicit choice, not just
            # a leftover default - previously this was silently ignored
            # whenever set_name happened to collide with an existing set
            # (e.g. a generic name like "Unsorted"), so newly generated
            # questions kept landing in whatever course that set already
            # happened to be in regardless of what was picked here. Only
            # override when a real course was chosen (not Uncategorized),
            # so leaving the dropdown untouched still can't accidentally
            # move an existing set out of a course it was deliberately filed
            # under.
            data["sets"][set_name]["course"] = course_id
        data["sets"][set_name]["questions"].append(entry)
        saved_count += 1

    backend.save_quiz_data(data)
    return jsonify({"saved": saved_count, "skipped_duplicates": skipped_duplicates, "skipped_invalid": skipped_invalid})


@app.route("/api/reset/<set_name>", methods=["POST"])
def reset_set(set_name):
    data = backend.load_quiz_data()
    if set_name in data["sets"]:
        for q in data["sets"][set_name]["questions"]:
            q["mastery"] = 0
            q["attempted"] = False
        backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/set-detail/<set_name>")
def set_detail(set_name):
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404
    questions = data["sets"][set_name]["questions"]
    # Attach an index so the frontend can reference each question unambiguously
    indexed = [{"index": i, **q} for i, q in enumerate(questions)]
    return jsonify({"set_name": set_name, "questions": indexed})


@app.route("/api/set-detail/<set_name>/source-material")
def set_source_material(set_name):
    """Find the material this set was generated from (if any), and whether
    the set already has code-practice questions in it (so Study Setup can
    offer "Generate more code practice" vs. "Generate code practice" for
    the first time) - code practice now lives as regular questions inside
    the set itself, same as flashcards, rather than a separate lookup.
    Also includes the material's walkthrough count directly here (rather
    than Study Setup making a second /walkthroughs round-trip just to
    learn a count it needs at the same moment) - the data's already
    loaded in this same request, so folding it in is free."""
    data = backend.load_quiz_data()
    material = backend.find_material_for_set(data, set_name)
    if not material:
        return jsonify({"material": None})

    set_questions = data["sets"].get(set_name, {}).get("questions", [])
    has_code_practice = any(q.get("question_type") == "code_practice" for q in set_questions)
    walkthrough_count = len(backend.get_walkthroughs_for_material(data, material["id"]))
    return jsonify({
        "material": {
            "id": material["id"],
            "title": material["title"],
            "has_raw_content": bool(material.get("raw_extracted_text")),
            "has_code_practice": has_code_practice,
            "walkthrough_count": walkthrough_count,
        }
    })


@app.route("/api/set-detail/<set_name>/question/<int:q_index>", methods=["PUT"])
def update_question(set_name, q_index):
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404
    questions = data["sets"][set_name]["questions"]
    if q_index < 0 or q_index >= len(questions):
        return jsonify({"error": "Question not found"}), 404

    body = request.json
    q = questions[q_index]
    q["question"] = body.get("question", q.get("question", ""))
    q["question_type"] = body.get("question_type", q.get("question_type", "multiple_choice"))
    q["choices"] = body.get("choices", q.get("choices", []))
    q["correct_answer"] = body.get("correct_answer") or None
    q["correct_answers"] = body.get("correct_answers", q.get("correct_answers", []))
    q["pairs"] = body.get("pairs", q.get("pairs", []))

    if q["question_type"] == "fill_in_blank":
        blanks = backend.normalize_blanks(body.get("blanks", q.get("blanks", [])))
        if not blanks or backend.count_blanks(q["question"]) != len(blanks) or any(not b["answers"] for b in blanks):
            return jsonify({"error": "The number of ___ blanks in the question has to match the number of answer lines."}), 400
        q["blanks"] = blanks
        q["choices"] = []
        q["correct_answer"] = backend.fill_in_blank_answer_display(blanks)
    elif q["question_type"] == "multiple_choice" and q["choices"]:
        snapped = backend.snap_to_choice(q["correct_answer"], q["choices"])
        if snapped is not None:
            q["correct_answer"] = snapped

    # Clear any cached generated distractors since the question content changed
    q.pop("generated_choices", None)

    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/set-detail/<set_name>/question/<int:q_index>", methods=["DELETE"])
def delete_question(set_name, q_index):
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404
    questions = data["sets"][set_name]["questions"]
    if q_index < 0 or q_index >= len(questions):
        return jsonify({"error": "Question not found"}), 404

    questions.pop(q_index)
    backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/sets/<set_name>", methods=["DELETE"])
def delete_set(set_name):
    data = backend.load_quiz_data()
    if set_name in data["sets"]:
        del data["sets"][set_name]
        # If a material was linked to this set (its flashcards were
        # generated from that material), clear the link so the material
        # page stops claiming "Flashcards ready" for a set that no longer
        # exists - otherwise it's a dangling reference the person has no
        # way to notice or fix.
        material = backend.find_material_for_set(data, set_name)
        if material:
            backend.link_material_to_set(data, material["id"], None)
        backend.save_quiz_data(data)
    return jsonify({"ok": True})


@app.route("/api/sets/merge-preview", methods=["POST"])
def merge_preview():
    """Check for duplicate questions between two sets before merging, so the user can review first."""
    body = request.json
    source_set = body["source_set"]
    target_set = body["target_set"]

    data = backend.load_quiz_data()
    if source_set not in data["sets"] or target_set not in data["sets"]:
        return jsonify({"error": "One or both sets not found"}), 404

    source_questions = data["sets"][source_set]["questions"]
    target_questions = data["sets"][target_set]["questions"]

    dupe_pairs = backend.find_cross_set_duplicates(target_questions, source_questions)
    duplicates = [
        {
            "target_index": t_idx,
            "source_index": s_idx,
            "target_question": target_questions[t_idx].get("question", ""),
            "source_question": source_questions[s_idx].get("question", ""),
        }
        for t_idx, s_idx in dupe_pairs
    ]

    return jsonify({
        "source_count": len(source_questions),
        "target_count": len(target_questions),
        "duplicates": duplicates,
    })


@app.route("/api/sets/merge", methods=["POST"])
def merge_sets():
    """Merge source_set's questions into target_set, then delete source_set.
    skip_source_indices: indices within source_set to exclude from the merge (e.g. confirmed duplicates)."""
    body = request.json
    source_set = body["source_set"]
    target_set = body["target_set"]
    skip_source_indices = set(body.get("skip_source_indices", []))

    data = backend.load_quiz_data()
    if source_set not in data["sets"] or target_set not in data["sets"]:
        return jsonify({"error": "One or both sets not found"}), 404
    if source_set == target_set:
        return jsonify({"error": "Cannot merge a set into itself"}), 400

    source_questions = data["sets"][source_set]["questions"]
    questions_to_add = [q for i, q in enumerate(source_questions) if i not in skip_source_indices]

    data["sets"][target_set]["questions"].extend(questions_to_add)
    del data["sets"][source_set]

    # If a material was linked to the set that just got merged away, re-point
    # it to the target set - the questions still exist, just under a
    # different name now, rather than leaving a dangling reference to a
    # set name that no longer exists.
    source_material = backend.find_material_for_set(data, source_set)
    if source_material:
        backend.link_material_to_set(data, source_material["id"], target_set)

    backend.save_quiz_data(data)

    return jsonify({"ok": True, "merged_count": len(data["sets"][target_set]["questions"])})


@app.route("/api/set-detail/<set_name>/find-duplicates")
def find_duplicates_in_set(set_name):
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404

    questions = data["sets"][set_name]["questions"]
    dupe_pairs = backend.find_duplicate_questions(questions)

    duplicates = [
        {
            "original_index": orig_idx,
            "duplicate_index": dup_idx,
            "question_text": questions[dup_idx].get("question", ""),
        }
        for orig_idx, dup_idx in dupe_pairs
    ]

    return jsonify({"duplicates": duplicates})


@app.route("/api/set-detail/<set_name>/quality")
def set_quality(set_name):
    """Local scan, no API call: how many questions refer to slides/modules or give the answer away by length."""
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404
    qs = data["sets"][set_name]["questions"]
    meta = length = 0
    for q in qs:
        iss = backend.question_issues(q)
        meta += "meta" in iss
        length += "length" in iss
    return jsonify({"total": len(qs), "meta": meta, "length": length})


@app.route("/api/set-detail/<set_name>/fix-questions", methods=["POST"])
def fix_set_questions(set_name):
    """Rewrite the questions that refer to slides/modules or whose right answer is the longest choice."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404
    qs = data["sets"][set_name]["questions"]
    try:
        res = backend.refine_questions(qs, api_key)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    # re-load in case anything changed while the model was working
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404
    current = data["sets"][set_name]["questions"]
    by_id = {q.get("id"): q for q in current}
    drop_ids = {qs[i].get("id") for i in res["drop"]}
    new_list = []
    fixed = 0
    for i, q in enumerate(qs):
        qid = q.get("id")
        if qid in drop_ids or qid not in by_id:
            continue
        if i in res["replace"]:
            new_list.append(res["replace"][i]); fixed += 1
        else:
            new_list.append(by_id[qid])
    data["sets"][set_name]["questions"] = new_list
    backend.save_quiz_data(data)
    return jsonify({"fixed": fixed, "dropped": len(drop_ids), "flagged": res["flagged"], "left": res["flagged"] - fixed - len(drop_ids), "remaining": len(new_list)})


@app.route("/api/set-detail/<set_name>/variations", methods=["POST"])
def make_variations(set_name):
    """Create a NEW set with fresh questions on the same ideas as this one."""
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400
    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404
    src = data["sets"][set_name]["questions"]
    course = data["sets"][set_name].get("course", backend.UNCATEGORIZED_ID)
    try:
        made = backend.generate_variations(src, api_key)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    if not made:
        return jsonify({"error": "Couldn't write fresh questions this time. Try again."}), 500
    data = backend.load_quiz_data()
    base = set_name.split(" (fresh ")[0]
    n = 1
    while f"{base} (fresh {n})" in data["sets"]:
        n += 1
    new_name = f"{base} (fresh {n})"
    data["sets"][new_name] = {"questions": made, "course": course}
    backend.save_quiz_data(data)
    return jsonify({"set_name": new_name, "count": len(made), "source_count": len(src)})


@app.route("/api/set-detail/<set_name>/delete-duplicates", methods=["POST"])
def delete_duplicates_in_set(set_name):
    """Delete a specific list of question indices (the confirmed duplicates) from a set."""
    body = request.json
    indices_to_delete = set(body.get("indices", []))

    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404

    questions = data["sets"][set_name]["questions"]
    remaining = [q for i, q in enumerate(questions) if i not in indices_to_delete]
    data["sets"][set_name]["questions"] = remaining
    backend.save_quiz_data(data)

    return jsonify({"ok": True, "deleted_count": len(indices_to_delete), "remaining_count": len(remaining)})


@app.route("/api/study/start", methods=["POST"])
def start_study():
    body = request.json
    set_name = body["set_name"]
    included_types = body.get("included_types", ["multiple_choice", "true_false", "multi_select", "matching", "fill_in_blank"])
    force_mode = body.get("force_mode", "auto")
    single_question_id = body.get("single_question_id")

    if single_question_id:
        # included_types is used purely for progress-breakdown filtering in
        # this mode (the question itself is picked directly by id, not from
        # a type-filtered pool) - make sure it actually includes this
        # question's real type regardless of what was passed in, so the
        # progress bar for this one-question session isn't accidentally
        # empty because the type wasn't in some default list.
        data = backend.load_quiz_data()
        q_list = data.get("sets", {}).get(set_name, {}).get("questions", [])
        target_q = next((q for q in q_list if q.get("id") == single_question_id), None)
        if target_q:
            actual_type = target_q.get("question_type", "multiple_choice")
            if actual_type not in included_types:
                included_types = included_types + [actual_type]

    session_id = str(uuid.uuid4())
    active_sessions[session_id] = {
        "set_name": set_name,
        "included_types": included_types,
        "force_mode": force_mode,
        "single_question_id": single_question_id,
    }

    return jsonify({"session_id": session_id, **fetch_next_question(session_id)})


@app.route("/api/study/<session_id>/current-card")
def current_card(session_id):
    """The stored (not converted) card the person is looking at, so it can be edited or removed mid-session."""
    session = active_sessions.get(session_id)
    if not session:
        return jsonify({"error": "Invalid session"}), 400
    questions = backend.load_quiz_data()["sets"].get(session["set_name"], {}).get("questions", [])
    for i, q in enumerate(questions):
        if q.get("id") == session.get("current_question_id"):
            return jsonify({"set_name": session["set_name"], "index": i, "card": q})
    return jsonify({"error": "Card not found"}), 404


@app.route("/api/study/next/<session_id>")
def next_question(session_id):
    if session_id not in active_sessions:
        return jsonify({"error": "Invalid session"}), 400
    return jsonify(fetch_next_question(session_id))


def fetch_next_question(session_id):
    session = active_sessions[session_id]
    data = backend.load_quiz_data()
    set_name = session["set_name"]
    questions = data["sets"][set_name]["questions"]
    included_types = session["included_types"]

    single_question_id = session.get("single_question_id")
    if single_question_id:
        # Single-question practice session (launched from the recap/"all
        # cards" screen) - study exactly the one question the person
        # clicked, not a pool pick. Ends after one answer regardless of
        # mastery, rather than continuing to serve more questions.
        if session.get("single_question_answered"):
            return {"done": True, "single_question": True, "progress": backend.progress_breakdown(questions, included_types)}
        question = next((q for q in questions if q.get("id") == single_question_id), None)
        if question is None:
            return {"done": True, "single_question": True, "progress": backend.progress_breakdown(questions, included_types)}
        breakdown = backend.progress_breakdown(questions, included_types)
    else:
        breakdown = backend.progress_breakdown(questions, included_types)
        pool = backend.get_pool(questions, included_types)

        if not pool:
            return {
                "done": True,
                "single_question": False,
                "progress": breakdown,
            }

        question = backend.pick_next_question(questions, included_types)

    # A question whose own type is switched off is re-presented in a format
    # that's still on (see backend.derive_for_types), so unchecking a type
    # changes HOW a concept is shown instead of dropping it. Single-question
    # practice always uses the question's own format. Mastery and grading
    # attribution stay with the original question's id.
    native_question = question
    derived = None
    if not single_question_id:
        derived = backend.derive_for_types(question, included_types, questions, backend.get_api_key())
    session["derived"] = derived
    session["derived_for"] = native_question.get("id") if derived is not None else None
    format_note = None if single_question_id else backend.format_note_for(native_question, derived, included_types)
    if derived is not None:
        question = derived

    mode = backend.effective_display_mode(question, session["force_mode"])

    choices = None
    matching_data = None
    logic_data = None
    code_data = None
    if mode == "multiple_choice":
        choices = backend.ensure_choices_exist(question, backend.get_api_key())
        choices = list(choices)
        random.shuffle(choices)
        backend.save_quiz_data(data)
    elif mode == "multi_select":
        choices = list(question.get("choices", []))
        random.shuffle(choices)
    elif mode == "true_false":
        choices = ["True", "False"]
    elif mode == "matching":
        pairs = question.get("pairs", [])
        prompts = [{"text": p["prompt"], "pair_index": i} for i, p in enumerate(pairs)]
        answers = [{"text": p["answer"], "pair_index": i} for i, p in enumerate(pairs)]
        random.shuffle(prompts)
        random.shuffle(answers)
        matching_data = {"prompts": prompts, "answers": answers}
    elif mode == "symbolic_translation":
        # Only the sentence to translate goes to the frontend - correct_tokens
        # never leaves the server before the answer is checked.
        logic_data = {"kind": "symbolic_translation"}
    elif mode == "truth_table":
        expr_tokens = question.get("expr_tokens", [])
        try:
            table = backend.generate_truth_table(expr_tokens)
            logic_data = {
                "kind": "truth_table",
                "variables": table["variables"],
                "expression_display": backend.logic_tokens_to_display(expr_tokens),
                # Row VALUES (the T/F combinations) are fine to send - those
                # are just the table's structure, not the answer. The RESULT
                # column is withheld; the person fills that in.
                "rows": [row["values"] for row in table["rows"]],
            }
        except backend.LogicParseError:
            logic_data = {"kind": "truth_table", "error": "This question's expression couldn't be evaluated."}
    elif mode == "fill_in_blank":
        # Only the blank COUNT and a numbered copy of the sentence go to the
        # frontend - the accepted answers never leave the server before
        # grading, same as correct_tokens for symbolic_translation.
        logic_data = {
            "kind": "fill_in_blank",
            "blank_count": backend.count_blanks(question.get("question", "")),
            "numbered_text": backend.number_blanks(question.get("question", "")),
        }
    elif mode == "code_practice":
        # setup_code/starter_code are what the student needs to write and run
        # their attempt - reference_solution and expected_stdout are the
        # answer key and never go to the frontend before grading.
        code_data = {
            "setup_code": question.get("setup_code", ""),
            "starter_code": question.get("starter_code", ""),
        }

    session["current_question_id"] = question.get("id")

    return {
        "done": False,
        "single_question": bool(single_question_id),
        "progress": breakdown,
        "question": {
            "text": question["question"],
            "type": question.get("question_type", "multiple_choice"),
            "display_mode": mode,
            "choices": choices,
            "matching": matching_data,
            "logic": logic_data,
            "code": code_data,
            "format_note": format_note,
        },
    }


def _resolve_presented(session, target):
    """The version of the current question the person was actually shown -
    the converted copy if one was made, else the stored question."""
    derived = session.get("derived")
    if derived is not None and session.get("derived_for") == target.get("id"):
        return derived
    return target


@app.route("/api/study/check-pair", methods=["POST"])
def check_pair():
    """Instantly check one submitted prompt/answer pair for a matching question."""
    body = request.json
    session_id = body["session_id"]
    prompt_index = body["prompt_index"]
    answer_index = body["answer_index"]

    if session_id not in active_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_sessions[session_id]
    data = backend.load_quiz_data()
    set_name = session["set_name"]
    questions = data["sets"][set_name]["questions"]

    target = None
    for q in questions:
        if q.get("id") == session.get("current_question_id"):
            target = q
            break

    if target is None:
        return jsonify({"error": "Could not locate question"}), 400

    is_correct = prompt_index == answer_index

    return jsonify({"correct": is_correct})


@app.route("/api/study/complete-matching", methods=["POST"])
def complete_matching():
    """Called once every pair in a matching question has been correctly matched.
    Mastery increases regardless of how many wrong attempts happened along the way."""
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_sessions[session_id]
    data = backend.load_quiz_data()
    set_name = session["set_name"]
    questions = data["sets"][set_name]["questions"]

    target = None
    for q in questions:
        if q.get("id") == session.get("current_question_id"):
            target = q
            break

    if target is None:
        return jsonify({"error": "Could not locate question"}), 400

    target["mastery"] = target.get("mastery", 0) + 1
    target["attempted"] = True
    backend.save_quiz_data(data)

    breakdown = backend.progress_breakdown(questions, session["included_types"])

    return jsonify({
        "ok": True,
        "explanation": target.get("explanation"),
        "progress": breakdown,
    })


@app.route("/api/study/hint", methods=["POST"])
def get_hint():
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_sessions[session_id]
    data = backend.load_quiz_data()
    set_name = session["set_name"]
    questions = data["sets"][set_name]["questions"]

    target = None
    for q in questions:
        if q.get("id") == session.get("current_question_id"):
            target = q
            break

    if target is None:
        return jsonify({"error": "Could not locate question"}), 400
    target = _resolve_presented(session, target)

    q_type = target.get("question_type", "multiple_choice")
    if q_type == "multi_select":
        correct_display = ", ".join(target.get("correct_answers", []))
    elif q_type == "fill_in_blank":
        correct_display = backend.fill_in_blank_answer_display(target.get("blanks", []))
    else:
        correct_display = target.get("correct_answer", "")

    hint = backend.generate_hint(
        target.get("question", ""),
        correct_display,
        target.get("choices", []),
        backend.get_api_key(),
    )

    return jsonify({"hint": hint})


@app.route("/api/study/code-feedback", methods=["POST"])
def get_code_practice_feedback_route():
    """On-demand Claude review of a code-practice submission - only meant
    to be called after a wrong answer (the frontend only offers this then),
    so this always costs one API call, same tradeoff as Get Feedback did
    on the old standalone page, just moved into the study flow."""
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_sessions[session_id]
    data = backend.load_quiz_data()
    set_name = session["set_name"]
    questions = data["sets"][set_name]["questions"]

    target = None
    for q in questions:
        if q.get("id") == session.get("current_question_id"):
            target = q
            break

    if target is None:
        return jsonify({"error": "Could not locate question"}), 400
    if target.get("question_type") != "code_practice":
        return jsonify({"error": "This question isn't a code practice problem"}), 400

    submitted_code = body.get("code", "")
    execution_result = body.get("execution_result") or {}

    try:
        feedback = backend.get_code_practice_feedback(target, submitted_code, execution_result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"feedback": feedback})


@app.route("/api/study/code-hint", methods=["POST"])
def get_code_practice_hint_route():
    """Pre-submission hint for a code practice problem - distinct from
    code-feedback above, which reviews an actual attempt. This is for
    someone who hasn't written anything yet and doesn't know where to
    start; get_code_practice_hint is written to name relevant Python
    syntax/tools without narrating the solution."""
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_sessions[session_id]
    data = backend.load_quiz_data()
    set_name = session["set_name"]
    questions = data["sets"][set_name]["questions"]

    target = None
    for q in questions:
        if q.get("id") == session.get("current_question_id"):
            target = q
            break

    if target is None:
        return jsonify({"error": "Could not locate question"}), 400
    if target.get("question_type") != "code_practice":
        return jsonify({"error": "This question isn't a code practice problem"}), 400

    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400

    try:
        hint = backend.get_code_practice_hint(
            target.get("question", ""),
            target.get("starter_code", ""),
            target.get("reference_solution", ""),
            api_key,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"hint": hint})


@app.route("/api/study/answer", methods=["POST"])
def answer_question():
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_sessions[session_id]
    data = backend.load_quiz_data()
    set_name = session["set_name"]
    questions = data["sets"][set_name]["questions"]

    target = None
    for q in questions:
        if q.get("id") == session.get("current_question_id"):
            target = q
            break

    if target is None:
        return jsonify({"error": "Could not locate question"}), 400

    # Grade what the person was actually shown (possibly a converted copy),
    # but record mastery/attempts against the ORIGINAL stored question.
    original = target
    target = _resolve_presented(session, target)

    q_type = target.get("question_type", "multiple_choice")
    correct_answers_list = None
    blank_results = None
    code_execution_result = None

    if q_type == "multi_select":
        given_list = body.get("answers", [])
        correct_list = target.get("correct_answers", [])
        is_correct = len(correct_list) > 0 and backend.answers_match_set(given_list, correct_list)
        correct_answer_display = ", ".join(correct_list)
        correct_answers_list = correct_list

    elif q_type == "symbolic_translation":
        given_tokens = body.get("tokens", [])
        correct_tokens = target.get("correct_tokens", [])
        is_correct, parse_error = backend.check_symbolic_translation(given_tokens, correct_tokens)
        correct_answer_display = backend.logic_tokens_to_display(correct_tokens)
        # parse_error (e.g. "Mismatched parentheses") is surfaced via
        # is_correct=False rather than a 500 - a malformed attempt is a wrong
        # answer from the person's perspective, not a server error.

    elif q_type == "truth_table":
        # given_rows: {"true,false,...": true/false, ...} keyed by the comma-joined
        # lowercase T/F values in variable order (matches JS's native
        # String(bool) output, e.g. "false,true" - NOT Python's str(bool)
        # capitalization, which is why row_key below is .lower()'d before
        # comparing: a prior version compared "False,True" against the
        # frontend's "false,true" and never matched, silently grading every
        # truth-table submission wrong regardless of what was actually filled in.
        given_rows = body.get("rows", {})
        expr_tokens = target.get("expr_tokens", [])
        try:
            table = backend.generate_truth_table(expr_tokens)
            all_correct = True
            for row in table["rows"]:
                row_key = ",".join(str(row["values"][v]).lower() for v in table["variables"])
                given_value = given_rows.get(row_key)
                if given_value is None or bool(given_value) != row["result"]:
                    all_correct = False
                    break
            is_correct = all_correct
            correct_answer_display = "See completed table"
        except backend.LogicParseError:
            is_correct = False
            correct_answer_display = "This question's expression couldn't be evaluated."

    elif q_type == "code_practice":
        # Grading runs the submission (setup_code + the student's code) and
        # compares stdout to the verified expected_stdout captured at
        # generation time - not anything re-derived here. The reference
        # solution itself is never shown automatically; the person can ask
        # for Claude feedback separately if they got it wrong.
        submitted_code = body.get("code", "")
        is_correct, code_execution_result = backend.check_code_practice_answer(target, submitted_code)
        correct_answer_display = None

    elif q_type == "fill_in_blank":
        is_correct, blank_results, correct_answer_display = backend.check_fill_in_blank(
            body.get("blanks", []), target.get("blanks", []),
        )
    else:
        given_answer = body.get("answer", "")
        # resolve_mc_correct_answer maps a stored answer that's a slightly
        # reworded copy of a choice onto that choice's exact text, so sets
        # saved before the generation-time fix still grade correctly.
        correct = backend.resolve_mc_correct_answer(target)
        is_correct = correct is not None and backend.normalize_answer(given_answer) == backend.normalize_answer(correct)
        correct_answer_display = correct

    hint_used = body.get("hint_used", False)

    if is_correct:
        if not hint_used:
            original["mastery"] = original.get("mastery", 0) + 1
        # else: hint was used on a correct answer - hold mastery steady, no fake progress toward Mastered
    else:
        original["mastery"] = 0
    original["attempted"] = True

    if session.get("single_question_id"):
        # Single-question practice session - one answer is the whole
        # session; the next fetch_next_question call reports done=True
        # instead of continuing to pull more questions from the set.
        session["single_question_answered"] = True

    backend.save_quiz_data(data)

    breakdown = backend.progress_breakdown(questions, session["included_types"])

    return jsonify({
        "correct": is_correct,
        "correct_answer": correct_answer_display,
        "correct_answers": correct_answers_list,
        "blank_results": blank_results,
        "code_execution": code_execution_result,
        "explanation": original.get("explanation"),
        "progress": breakdown,
    })


@app.route("/api/test/start", methods=["POST"])
def start_test():
    data = backend.load_quiz_data()
    pool = backend.build_test_pool(data, per_set_count=5, total_cap=50)

    if not pool:
        return jsonify({"error": "No questions available to test. Add some sets first."}), 400

    session_id = str(uuid.uuid4())
    active_test_sessions[session_id] = {
        "data": data,
        "pool": pool,
        "current_index": 0,
        "correct_count": 0,
        "answered_count": 0,
    }

    return jsonify({"session_id": session_id, **fetch_next_test_question(session_id)})


@app.route("/api/test/next/<session_id>")
def next_test_question(session_id):
    if session_id not in active_test_sessions:
        return jsonify({"error": "Invalid session"}), 400
    return jsonify(fetch_next_test_question(session_id))


def fetch_next_test_question(session_id):
    session = active_test_sessions[session_id]
    pool = session["pool"]
    idx = session["current_index"]
    total = len(pool)

    if idx >= total:
        return {
            "done": True,
            "results": {
                "correct": session["correct_count"],
                "total": session["answered_count"],
            },
        }

    entry = pool[idx]
    question = entry["question"]
    q_type = question.get("question_type", "multiple_choice")

    choices = None
    matching_data = None
    logic_data = None
    code_data = None
    if q_type == "multiple_choice":
        choices = backend.ensure_choices_exist(question, backend.get_api_key())
        choices = list(choices)
        random.shuffle(choices)
        backend.save_quiz_data(session["data"])  # persist any newly-generated choices cache
    elif q_type == "multi_select":
        choices = list(question.get("choices", []))
        random.shuffle(choices)
    elif q_type == "true_false":
        choices = ["True", "False"]
    elif q_type == "matching":
        pairs = question.get("pairs", [])
        prompts = [{"text": p["prompt"], "pair_index": i} for i, p in enumerate(pairs)]
        answers = [{"text": p["answer"], "pair_index": i} for i, p in enumerate(pairs)]
        random.shuffle(prompts)
        random.shuffle(answers)
        matching_data = {"prompts": prompts, "answers": answers}
    elif q_type == "symbolic_translation":
        logic_data = {"kind": "symbolic_translation"}
    elif q_type == "truth_table":
        expr_tokens = question.get("expr_tokens", [])
        try:
            table = backend.generate_truth_table(expr_tokens)
            logic_data = {
                "kind": "truth_table",
                "variables": table["variables"],
                "expression_display": backend.logic_tokens_to_display(expr_tokens),
                "rows": [row["values"] for row in table["rows"]],
            }
        except backend.LogicParseError:
            logic_data = {"kind": "truth_table", "error": "This question's expression couldn't be evaluated."}
    elif q_type == "fill_in_blank":
        # Only the blank COUNT and a numbered copy of the sentence go to the
        # frontend - the accepted answers never leave the server before
        # grading, same as correct_tokens for symbolic_translation.
        logic_data = {
            "kind": "fill_in_blank",
            "blank_count": backend.count_blanks(question.get("question", "")),
            "numbered_text": backend.number_blanks(question.get("question", "")),
        }
    elif q_type == "code_practice":
        code_data = {
            "setup_code": question.get("setup_code", ""),
            "starter_code": question.get("starter_code", ""),
        }

    session["current_question_id"] = question.get("id")

    return {
        "done": False,
        "test_progress": {"current": idx + 1, "total": total},
        "question": {
            "text": question["question"],
            "type": q_type,
            "display_mode": q_type,
            "choices": choices,
            "matching": matching_data,
            "logic": logic_data,
            "code": code_data,
            "set_name": entry["set_name"],
        },
    }


@app.route("/api/test/answer", methods=["POST"])
def answer_test_question():
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_test_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_test_sessions[session_id]
    pool = session["pool"]
    idx = session["current_index"]
    question = pool[idx]["question"]

    q_type = question.get("question_type", "multiple_choice")
    correct_answers_list = None
    blank_results = None
    code_execution_result = None

    if q_type == "multi_select":
        given_list = body.get("answers", [])
        correct_list = question.get("correct_answers", [])
        is_correct = len(correct_list) > 0 and backend.answers_match_set(given_list, correct_list)
        correct_answer_display = ", ".join(correct_list)
        correct_answers_list = correct_list
    elif q_type == "symbolic_translation":
        given_tokens = body.get("tokens", [])
        correct_tokens = question.get("correct_tokens", [])
        is_correct, parse_error = backend.check_symbolic_translation(given_tokens, correct_tokens)
        correct_answer_display = backend.logic_tokens_to_display(correct_tokens)
    elif q_type == "truth_table":
        given_rows = body.get("rows", {})
        expr_tokens = question.get("expr_tokens", [])
        try:
            table = backend.generate_truth_table(expr_tokens)
            all_correct = True
            for row in table["rows"]:
                row_key = ",".join(str(row["values"][v]).lower() for v in table["variables"])
                given_value = given_rows.get(row_key)
                if given_value is None or bool(given_value) != row["result"]:
                    all_correct = False
                    break
            is_correct = all_correct
            correct_answer_display = "See completed table"
        except backend.LogicParseError:
            is_correct = False
            correct_answer_display = "This question's expression couldn't be evaluated."
    elif q_type == "code_practice":
        submitted_code = body.get("code", "")
        is_correct, code_execution_result = backend.check_code_practice_answer(question, submitted_code)
        correct_answer_display = None
    elif q_type == "fill_in_blank":
        is_correct, blank_results, correct_answer_display = backend.check_fill_in_blank(
            body.get("blanks", []), question.get("blanks", []),
        )
    else:
        given_answer = body.get("answer", "")
        # resolve_mc_correct_answer maps a stored answer that's a slightly
        # reworded copy of a choice onto that choice's exact text, so sets
        # saved before the generation-time fix still grade correctly.
        correct = backend.resolve_mc_correct_answer(question)
        is_correct = correct is not None and backend.normalize_answer(given_answer) == backend.normalize_answer(correct)
        correct_answer_display = correct

    session["answered_count"] += 1
    if is_correct:
        session["correct_count"] += 1
    session["current_index"] += 1

    # Test mode is a no-stakes practice run - deliberately does NOT touch mastery,
    # attempted, or call save_quiz_data. Regular study progress is untouched.

    return jsonify({
        "correct": is_correct,
        "correct_answer": correct_answer_display,
        "correct_answers": correct_answers_list,
        "blank_results": blank_results,
        "code_execution": code_execution_result,
        "score": {"correct": session["correct_count"], "answered": session["answered_count"]},
    })


@app.route("/api/test/check-pair", methods=["POST"])
def check_test_pair():
    body = request.json
    session_id = body["session_id"]
    prompt_index = body["prompt_index"]
    answer_index = body["answer_index"]

    if session_id not in active_test_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_test_sessions[session_id]
    pool = session["pool"]
    idx = session["current_index"]
    question = pool[idx]["question"]

    is_correct = prompt_index == answer_index

    return jsonify({"correct": is_correct})


@app.route("/api/test/complete-matching", methods=["POST"])
def complete_test_matching():
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_test_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_test_sessions[session_id]
    session["answered_count"] += 1
    session["correct_count"] += 1
    session["current_index"] += 1

    return jsonify({"ok": True, "score": {"correct": session["correct_count"], "answered": session["answered_count"]}})


active_set_test_sessions = {}


@app.route("/api/test/start-set", methods=["POST"])
def start_set_test():
    body = request.json
    set_name = body["set_name"]

    data = backend.load_quiz_data()
    if set_name not in data["sets"]:
        return jsonify({"error": "Set not found"}), 404

    questions = data["sets"][set_name]["questions"]
    if not questions:
        return jsonify({"error": "This set has no questions."}), 400

    queue = [{"set_name": set_name, "question": q, "missed_before": False} for q in questions]

    session_id = str(uuid.uuid4())
    active_set_test_sessions[session_id] = {
        "data": data,
        "set_name": set_name,
        "queue": queue,
        "total_questions": len(questions),
        "answered_first_pass": 0,
        "correct_first_pass": 0,
        "missed_ids": set(),
    }

    return jsonify({"session_id": session_id, **fetch_next_set_test_question(session_id)})


@app.route("/api/test/next-set/<session_id>")
def next_set_test_question(session_id):
    if session_id not in active_set_test_sessions:
        return jsonify({"error": "Invalid session"}), 400
    return jsonify(fetch_next_set_test_question(session_id))


def fetch_next_set_test_question(session_id):
    session = active_set_test_sessions[session_id]
    queue = session["queue"]

    if not queue:
        return {
            "done": True,
            "results": {
                "correct_first_pass": session["correct_first_pass"],
                "total": session["total_questions"],
                "missed_count": len(session["missed_ids"]),
            },
        }

    entry = queue[0]
    question = entry["question"]
    q_type = question.get("question_type", "multiple_choice")

    choices = None
    matching_data = None
    logic_data = None
    code_data = None
    if q_type == "multiple_choice":
        choices = backend.ensure_choices_exist(question, backend.get_api_key())
        choices = list(choices)
        random.shuffle(choices)
        backend.save_quiz_data(session["data"])  # persist any newly-generated choices cache
    elif q_type == "multi_select":
        choices = list(question.get("choices", []))
        random.shuffle(choices)
    elif q_type == "true_false":
        choices = ["True", "False"]
    elif q_type == "matching":
        pairs = question.get("pairs", [])
        prompts = [{"text": p["prompt"], "pair_index": i} for i, p in enumerate(pairs)]
        answers = [{"text": p["answer"], "pair_index": i} for i, p in enumerate(pairs)]
        random.shuffle(prompts)
        random.shuffle(answers)
        matching_data = {"prompts": prompts, "answers": answers}
    elif q_type == "symbolic_translation":
        logic_data = {"kind": "symbolic_translation"}
    elif q_type == "truth_table":
        expr_tokens = question.get("expr_tokens", [])
        try:
            table = backend.generate_truth_table(expr_tokens)
            logic_data = {
                "kind": "truth_table",
                "variables": table["variables"],
                "expression_display": backend.logic_tokens_to_display(expr_tokens),
                "rows": [row["values"] for row in table["rows"]],
            }
        except backend.LogicParseError:
            logic_data = {"kind": "truth_table", "error": "This question's expression couldn't be evaluated."}
    elif q_type == "fill_in_blank":
        # Only the blank COUNT and a numbered copy of the sentence go to the
        # frontend - the accepted answers never leave the server before
        # grading, same as correct_tokens for symbolic_translation.
        logic_data = {
            "kind": "fill_in_blank",
            "blank_count": backend.count_blanks(question.get("question", "")),
            "numbered_text": backend.number_blanks(question.get("question", "")),
        }
    elif q_type == "code_practice":
        code_data = {
            "setup_code": question.get("setup_code", ""),
            "starter_code": question.get("starter_code", ""),
        }

    session["current_question_id"] = question.get("id")

    remaining_first_pass = sum(1 for e in queue if not e["missed_before"])
    is_retry = entry["missed_before"]

    return {
        "done": False,
        "test_progress": {
            "remaining": len(queue),
            "total": session["total_questions"],
            "is_retry": is_retry,
            "missed_remaining": len(session["missed_ids"]),
        },
        "question": {
            "text": question["question"],
            "type": q_type,
            "display_mode": q_type,
            "choices": choices,
            "matching": matching_data,
            "logic": logic_data,
            "code": code_data,
            "set_name": entry["set_name"],
        },
    }


@app.route("/api/test/answer-set", methods=["POST"])
def answer_set_test_question():
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_set_test_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_set_test_sessions[session_id]
    queue = session["queue"]
    entry = queue.pop(0)
    question = entry["question"]
    q_id = question.get("id")

    q_type = question.get("question_type", "multiple_choice")
    correct_answers_list = None
    blank_results = None
    code_execution_result = None

    if q_type == "multi_select":
        given_list = body.get("answers", [])
        correct_list = question.get("correct_answers", [])
        is_correct = len(correct_list) > 0 and backend.answers_match_set(given_list, correct_list)
        correct_answer_display = ", ".join(correct_list)
        correct_answers_list = correct_list
    elif q_type == "symbolic_translation":
        given_tokens = body.get("tokens", [])
        correct_tokens = question.get("correct_tokens", [])
        is_correct, parse_error = backend.check_symbolic_translation(given_tokens, correct_tokens)
        correct_answer_display = backend.logic_tokens_to_display(correct_tokens)
    elif q_type == "truth_table":
        given_rows = body.get("rows", {})
        expr_tokens = question.get("expr_tokens", [])
        try:
            table = backend.generate_truth_table(expr_tokens)
            all_correct = True
            for row in table["rows"]:
                row_key = ",".join(str(row["values"][v]).lower() for v in table["variables"])
                given_value = given_rows.get(row_key)
                if given_value is None or bool(given_value) != row["result"]:
                    all_correct = False
                    break
            is_correct = all_correct
            correct_answer_display = "See completed table"
        except backend.LogicParseError:
            is_correct = False
            correct_answer_display = "This question's expression couldn't be evaluated."
    elif q_type == "code_practice":
        submitted_code = body.get("code", "")
        is_correct, code_execution_result = backend.check_code_practice_answer(question, submitted_code)
        correct_answer_display = None
    elif q_type == "fill_in_blank":
        is_correct, blank_results, correct_answer_display = backend.check_fill_in_blank(
            body.get("blanks", []), question.get("blanks", []),
        )
    else:
        given_answer = body.get("answer", "")
        # resolve_mc_correct_answer maps a stored answer that's a slightly
        # reworded copy of a choice onto that choice's exact text, so sets
        # saved before the generation-time fix still grade correctly.
        correct = backend.resolve_mc_correct_answer(question)
        is_correct = correct is not None and backend.normalize_answer(given_answer) == backend.normalize_answer(correct)
        correct_answer_display = correct

    if not entry["missed_before"]:
        session["answered_first_pass"] += 1
        if is_correct:
            session["correct_first_pass"] += 1

    if is_correct:
        session["missed_ids"].discard(q_id)
    else:
        session["missed_ids"].add(q_id)
        # Send it to the back of the queue to retry later, marked so it no longer counts toward first-pass stats
        queue.append({"set_name": entry["set_name"], "question": question, "missed_before": True})

    # Test mode is a no-stakes practice run - deliberately does NOT touch mastery,
    # attempted, or call save_quiz_data (beyond the MC-choices cache above). Regular study progress is untouched.

    return jsonify({
        "correct": is_correct,
        "correct_answer": correct_answer_display,
        "correct_answers": correct_answers_list,
        "blank_results": blank_results,
        "code_execution": code_execution_result,
        "missed_remaining": len(session["missed_ids"]),
    })


@app.route("/api/test/check-pair-set", methods=["POST"])
def check_set_test_pair():
    body = request.json
    session_id = body["session_id"]
    prompt_index = body["prompt_index"]
    answer_index = body["answer_index"]

    if session_id not in active_set_test_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_set_test_sessions[session_id]
    queue = session["queue"]
    question = queue[0]["question"]

    is_correct = prompt_index == answer_index

    return jsonify({"correct": is_correct})


@app.route("/api/test/complete-matching-set", methods=["POST"])
def complete_set_test_matching():
    """Matching questions in set-test mode are graded as fully correct once every pair has
    been matched (wrong attempts along the way don't count against it, same as regular study),
    so a matching question is never sent to the retry queue - the retry queue only exists for
    genuinely wrong final answers on MC/true-false/multi-select."""
    body = request.json
    session_id = body["session_id"]

    if session_id not in active_set_test_sessions:
        return jsonify({"error": "Invalid session"}), 400

    session = active_set_test_sessions[session_id]
    entry = session["queue"].pop(0)

    if not entry["missed_before"]:
        session["answered_first_pass"] += 1
        session["correct_first_pass"] += 1

    return jsonify({"ok": True})



# ---------------- Mixed test: fresh questions from several sets ----------------
mixed_tests = {}


@app.route("/api/test/mixed/start", methods=["POST"])
def mixed_test_start():
    api_key = backend.get_api_key()
    if not api_key:
        return jsonify({"error": "Couldn't find Claude on this computer. Install the Claude app and sign in."}), 400
    body = request.json or {}
    names = [n for n in (body.get("set_names") or []) if isinstance(n, str)]
    try:
        count = int(body.get("count") or 35)
    except (TypeError, ValueError):
        count = 35
    count = max(10, min(40, count))
    data = backend.load_quiz_data()
    names = [n for n in names if n in data["sets"]]
    if not names:
        return jsonify({"error": "Choose at least one set."}), 400
    sources = backend.pick_mixed_sources(data, names, count + 5)
    if len(sources) < 5:
        return jsonify({"error": "Those sets don't have enough multiple choice, true/false, select-all or fill-in questions to build a test from."}), 400
    try:
        made = backend.generate_variations(sources, api_key)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    seen, unique = set(), []
    for q in made:
        key = backend.normalize_question_text(q["question"])
        if key not in seen:
            seen.add(key)
            unique.append(q)
    random.shuffle(unique)
    unique = unique[:count]
    if len(unique) < 8:
        return jsonify({"error": "Couldn't write enough fresh questions this time. Try again."}), 500
    sid = str(uuid.uuid4())
    mixed_tests[sid] = {"questions": unique, "results": {}, "set_names": names}
    return jsonify({"session_id": sid, "total": len(unique), "set_names": names,
                    "questions": [backend.mixed_public_question(i, q) for i, q in enumerate(unique)]})


@app.route("/api/test/mixed/answer", methods=["POST"])
def mixed_test_answer():
    body = request.json or {}
    s = mixed_tests.get(body.get("session_id"))
    if not s:
        return jsonify({"error": "That test is no longer available."}), 400
    try:
        i = int(body.get("index"))
        q = s["questions"][i]
    except (TypeError, ValueError, IndexError):
        return jsonify({"error": "Bad question number."}), 400
    if i in s["results"]:
        r = s["results"][i]
        return jsonify({"correct": r["correct"], "already": True, "correct_answer": backend.mixed_correct_display(q), "correct_answers": q.get("correct_answers") or []})
    ok, given, extra = backend.mixed_check(q, body)
    s["results"][i] = {"correct": ok, "given": given}
    return jsonify({"correct": ok, "correct_answer": backend.mixed_correct_display(q), "correct_answers": q.get("correct_answers") or [], **extra})


@app.route("/api/test/mixed/<session_id>/results")
def mixed_test_results(session_id):
    s = mixed_tests.get(session_id)
    if not s:
        return jsonify({"error": "That test is no longer available."}), 404
    out = backend.mixed_results(s)
    out["set_names"] = s["set_names"]
    return jsonify(out)


@app.route("/api/test/mixed/<session_id>/save-set", methods=["POST"])
def mixed_test_save_set(session_id):
    s = mixed_tests.get(session_id)
    if not s:
        return jsonify({"error": "That test is no longer available."}), 404
    data = backend.load_quiz_data()
    first = s["set_names"][0] if s["set_names"] else None
    course = data["sets"].get(first, {}).get("course", backend.UNCATEGORIZED_ID) if first else backend.UNCATEGORIZED_ID
    base = ((request.json or {}).get("name") or "Fresh test questions").strip() or "Fresh test questions"
    name, n = base, 2
    while name in data["sets"]:
        name = f"{base} {n}"
        n += 1
    cleaned = []
    for q in s["questions"]:
        e = {k: v for k, v in q.items() if not k.startswith("_")}
        e["id"] = str(uuid.uuid4())
        cleaned.append(e)
    data["sets"][name] = {"questions": cleaned, "course": course}
    backend.save_quiz_data(data)
    return jsonify({"set_name": name, "count": len(cleaned)})


if __name__ == "__main__":
    app.run(port=5000, debug=False, threaded=True)

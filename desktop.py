import threading
import webview
from app import app


def run_flask():
    # threaded=True is essential here: without it, Flask's dev server
    # handles one request at a time, so a single slow request (e.g.
    # summarizing a notebook, which waits on the Claude API) blocks every
    # other request too - including basic page navigation - making the
    # whole app appear frozen on pywebview's native "Loading..." screen
    # until that one request finishes or times out.
    app.run(port=5000, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()

    webview.create_window("recall.", "http://127.0.0.1:5000", width=1000, height=700, min_size=(760, 560))
    webview.start(debug=False)

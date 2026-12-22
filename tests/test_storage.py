"""The data file must survive several requests at once."""
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import backend  # noqa: E402


def test_reads_never_see_a_half_written_file(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "DATA_PATH", str(tmp_path / "quiz_data.json"))
    data = backend.load_quiz_data()
    data["sets"] = {f"Set {i}": {"course": backend.UNCATEGORIZED_ID, "questions": []} for i in range(500)}
    backend.save_quiz_data(data)
    errors, stop = [], threading.Event()

    def read():
        while not stop.is_set():
            try:
                assert len(backend.load_quiz_data()["sets"]) == 500
            except Exception as e:
                errors.append(e)
                return

    readers = [threading.Thread(target=read) for _ in range(4)]
    for r in readers:
        r.start()
    for _ in range(40):
        backend.save_quiz_data(data)
    stop.set()
    for r in readers:
        r.join()
    assert not errors
    assert os.listdir(tmp_path) == ["quiz_data.json"]

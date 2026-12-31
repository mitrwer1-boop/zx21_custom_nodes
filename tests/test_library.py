"""Offline migration, retention and model metadata checks."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nodes import library
from nodes.model_selector import describe


def test_library():
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "legacy.txt"
        old = [{"timestamp": "2024-12-25 12:00:00", "prompt": "Снег", "response": "Зима"}]
        source.write_text(json.dumps(old), encoding="utf-8")
        with patch.object(library, "LEGACY", source):
            assert library.latest() == old == library.latest()
            assert library.browse({"q": "ЗИМА", "from": "2024-12-25", "to": "2024-12-25"})["items"]
            assert not library.browse({"from": "2025-01-01"})["items"]
            library.change({"action": "favorite", "id": 1, "value": True})
            with library.connect() as db:
                db.executemany("INSERT INTO turns(timestamp,prompt,response) VALUES('2025','x',?)",
                               [(str(i),) for i in range(999)])
            for i in range(12):
                library.save(source, "hello", "answer", f"m{i}", {"completion_tokens": 9}, 1.5)
            assert len(library.browse({})["items"]) == 1000
            assert library.browse({"id": "2"})["item"] is None
            assert library.browse({"star": "1"})["items"][0]["id"] == 1
            assert library.recent() == [f"m{i}" for i in range(11, 1, -1)]
            row = library.browse({"model": "m11"})["items"][0]
            detail = library.browse({"id": row["id"]})["item"]
            assert detail["seconds"] == 1.5 and detail["output_tokens"] == 9
            assert "reasoning" not in detail
            assert library.change({"action": "delete", "id": 1})["ok"]
            assert not library.browse({"q": "снег"})["items"]
            assert json.loads(source.read_text()) == old
            meta = describe(["simple", {"id": "lab/vision", "context_length": 8192,
                             "architecture": {"input_modalities": ["image"]},
                             "supported_parameters": ["reasoning_effort"]}])
            assert meta["lab/vision"] == dict(provider="lab", vision=True, reasoning=True, context=8192)
            assert not meta["simple"]["vision"]
            library.catalog("one", meta)
            assert library.catalog("one")[1] == meta and library.catalog("two") is None


if __name__ == "__main__":
    test_library()
    print("Migration, search, favorites, retention, recent, export data and catalog passed")

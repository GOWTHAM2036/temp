from __future__ import annotations

import json

from app.rag.document_loaders import DocumentLoader


def test_loader_reads_text_csv_and_json(tmp_path) -> None:
    loader = DocumentLoader()
    text_path = tmp_path / "notes.txt"
    csv_path = tmp_path / "data.csv"
    json_path = tmp_path / "data.json"
    text_path.write_text("Hello retrieval", encoding="utf-8")
    csv_path.write_text("name,value\nprecision,0.8\n", encoding="utf-8")
    json_path.write_text(json.dumps({"metric": "mrr"}), encoding="utf-8")

    text_doc = loader.load_path(text_path, document_id="t1")[0]
    csv_doc = loader.load_path(csv_path, document_id="c1")[0]
    json_doc = loader.load_path(json_path, document_id="j1")[0]

    assert text_doc.source_type == "txt"
    assert "precision" in csv_doc.text
    assert "mrr" in json_doc.text


def test_loader_rejects_unsupported_file(tmp_path) -> None:
    path = tmp_path / "image.exe"
    path.write_text("bad", encoding="utf-8")

    try:
        DocumentLoader().load_path(path)
    except ValueError as exc:
        assert "unsupported" in str(exc).lower()
    else:
        raise AssertionError("unsupported extension was accepted")

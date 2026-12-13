import index_docs

TITLE = "Title: วัดธาตุทอง (Wat That Thong)"


def test_long_line_is_split_to_fit_max_chars():
    content = TITLE + "\n" + "ก" * 3300 + "\nshort line"
    chunks = index_docs.split_into_chunks(content, max_chars=1000)
    assert all(len(c) <= 1000 for c in chunks)
    assert "".join(c.replace(TITLE + "\n", "", 1) for c in chunks).count("ก") == 3300


def test_every_chunk_starts_with_title():
    content = TITLE + "\n" + "\n".join(["ข" * 300] * 10)
    chunks = index_docs.split_into_chunks(content, max_chars=1000)
    assert len(chunks) > 1
    assert all(c.startswith(TITLE + "\n") for c in chunks)


def test_no_title_only_chunks():
    content = TITLE + "\n" + "ค" * 3300 + "\n\n\n" + "ง" * 50
    chunks = index_docs.split_into_chunks(content, max_chars=1000)
    assert all(c.strip() != TITLE for c in chunks)


def test_title_only_document_still_indexed():
    assert index_docs.split_into_chunks(TITLE) == [TITLE]


def test_default_index_url_matches_compose_port(monkeypatch):
    monkeypatch.delenv("INDEX_URL", raising=False)
    assert index_docs.default_index_url() == "http://localhost:5001/index"


def test_index_url_overridable_by_env(monkeypatch):
    monkeypatch.setenv("INDEX_URL", "http://example:9999/index")
    assert index_docs.default_index_url() == "http://example:9999/index"

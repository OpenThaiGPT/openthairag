import requests


def _calls(web, name):
    return [c for c in web.collection.calls if c[0] == name]


# --- /delete: filter-expression injection -------------------------------------

def test_delete_rejects_expression_injection(client, web):
    resp = client.delete("/delete/1 or id > 0")
    assert resp.status_code == 400
    assert _calls(web, "delete") == []


def test_delete_rejects_non_ascii_digits(client, web):
    resp = client.delete("/delete/๑๒")  # Thai digits pass str.isdigit()
    assert resp.status_code == 400
    assert _calls(web, "delete") == []


def test_delete_single_id(client, web):
    resp = client.delete("/delete/42")
    assert resp.status_code == 200
    assert _calls(web, "delete")[0][2]["expr"] == "id == 42"


def test_delete_all(client, web):
    resp = client.delete("/delete/*")
    assert resp.status_code == 200
    assert _calls(web, "delete")[0][2]["expr"] == "id >= 0"


# --- /list: filter-expression injection ---------------------------------------

def test_list_quotes_are_escaped(client, web):
    resp = client.get("/list", query_string={"query": "x' or text like '%"})
    assert resp.status_code == 200
    expr = _calls(web, "query")[0][2]["expr"]
    assert expr == r'''text like "%x' or text like '\\%%"'''


def test_list_double_quote_and_backslash_escaped(client, web):
    # Two escaping layers (verified on Milvus 2.4.7): LIKE turns `\` into
    # `\\`, then the string literal doubles every backslash again.
    client.get("/list", query_string={"query": 'a"b\\c'})
    expr = _calls(web, "query")[0][2]["expr"]
    assert expr == r'text like "%a\"b\\\\c%"'


def test_list_like_wildcards_match_literally(client, web):
    client.get("/list", query_string={"query": "50%_off"})
    expr = _calls(web, "query")[0][2]["expr"]
    assert expr == r'text like "%50\\%\\_off%"'


def test_list_keeps_thai_text_readable(client, web):
    client.get("/list", query_string={"query": "วัด"})
    assert _calls(web, "query")[0][2]["expr"] == 'text like "%วัด%"'


def test_list_bad_limit_is_400(client):
    assert client.get("/list?limit=abc").status_code == 400


# --- request validation --------------------------------------------------------

def test_index_non_json_body_is_400(client):
    resp = client.post("/index", data="hello", content_type="text/plain")
    assert resp.status_code == 400


def test_completions_non_json_body_is_400(client):
    resp = client.post("/completions", data="hello", content_type="text/plain")
    assert resp.status_code == 400


def test_completions_missing_prompt_is_400(client):
    assert client.post("/completions", json={}).status_code == 400


# --- upstream LLM calls --------------------------------------------------------

class _FakeResponse:
    def __init__(self, status_code=200, body=None, lines=()):
        self.status_code = status_code
        self._body = body
        self._lines = lines
        self.text = "" if body is None else str(body)

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body

    def iter_lines(self):
        return iter(self._lines)

    def close(self):
        pass


def test_upstream_call_has_timeout(client, web, monkeypatch):
    seen = {}

    def fake_post(url, **kwargs):
        seen.update(kwargs)
        return _FakeResponse(body={"choices": []})

    monkeypatch.setattr(web.requests, "post", fake_post)
    resp = client.post("/completions", json={"prompt": "hi"})
    assert resp.status_code == 200
    assert seen.get("timeout")


def test_upstream_timeout_is_504(client, web, monkeypatch):
    def fake_post(url, **kwargs):
        raise requests.Timeout()

    monkeypatch.setattr(web.requests, "post", fake_post)
    resp = client.post("/completions", json={"prompt": "hi"})
    assert resp.status_code == 504


def test_upstream_unreachable_is_502(client, web, monkeypatch):
    def fake_post(url, **kwargs):
        raise requests.ConnectionError()

    monkeypatch.setattr(web.requests, "post", fake_post)
    resp = client.post("/completions", json={"prompt": "hi", "stream": True})
    assert resp.status_code == 502


def test_upstream_non_json_is_502(client, web, monkeypatch):
    monkeypatch.setattr(web.requests, "post", lambda url, **k: _FakeResponse(body=None))
    resp = client.post("/completions", json={"prompt": "hi"})
    assert resp.status_code == 502


def test_stream_passes_through_sse_lines(client, web, monkeypatch):
    monkeypatch.setattr(
        web.requests,
        "post",
        lambda url, **k: _FakeResponse(lines=[b'data: {"x":1}', b"", b"data: [DONE]"]),
    )
    resp = client.post("/completions", json={"prompt": "hi", "stream": True})
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert 'data: {"x":1}\n\n' in body and "data: [DONE]\n\n" in body

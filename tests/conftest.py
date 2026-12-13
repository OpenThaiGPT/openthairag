"""Test setup: stub heavy/remote dependencies so app modules import offline.

web.py connects to Milvus and loads BAAI/bge-m3 at import time. These stubs
replace pymilvus, torch and transformers with in-memory fakes so the Flask
routes can be exercised without a database, GPU or model download.
"""
import contextlib
import os
import sys
import types

import pytest
# Import before stubbing torch: scipy (via sklearn) probes sys.modules["torch"].
import sklearn.metrics.pairwise  # noqa: F401

APP_DIR = os.path.join(os.path.dirname(__file__), "..", "app")
sys.path.insert(0, os.path.abspath(APP_DIR))


class FakeCollection:
    def __init__(self, *args, **kwargs):
        self.calls = []

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))

    def load(self):
        self._record("load")

    def create_index(self, *args, **kwargs):
        self._record("create_index", *args, **kwargs)

    def flush(self):
        self._record("flush")

    def insert(self, rows):
        self._record("insert", rows)
        return types.SimpleNamespace(primary_keys=[1])

    def delete(self, expr):
        self._record("delete", expr=expr)
        return types.SimpleNamespace(delete_count=0)

    def query(self, **kwargs):
        self._record("query", **kwargs)
        return []

    def search(self, **kwargs):
        self._record("search", **kwargs)
        return []


def _install_stubs():
    pymilvus = types.ModuleType("pymilvus")
    pymilvus.connections = types.SimpleNamespace(connect=lambda *a, **k: None)
    pymilvus.utility = types.SimpleNamespace(has_collection=lambda name: True)
    pymilvus.Collection = FakeCollection
    pymilvus.FieldSchema = lambda *a, **k: None
    pymilvus.CollectionSchema = lambda *a, **k: None
    pymilvus.DataType = types.SimpleNamespace(INT64=0, FLOAT_VECTOR=1, VARCHAR=2)
    sys.modules["pymilvus"] = pymilvus

    torch = types.ModuleType("torch")
    torch.no_grad = contextlib.nullcontext
    sys.modules["torch"] = torch

    transformers = types.ModuleType("transformers")
    loader = types.SimpleNamespace(from_pretrained=lambda name: object())
    transformers.AutoModel = loader
    transformers.AutoTokenizer = loader
    sys.modules["transformers"] = transformers


_install_stubs()


@pytest.fixture
def web(monkeypatch):
    import web as web_module

    fake = FakeCollection()
    monkeypatch.setattr(web_module, "collection", fake)
    monkeypatch.setattr(
        web_module, "embed_text", lambda text: [0.0] * 1024
    )
    return web_module


@pytest.fixture
def client(web):
    web.app.config["TESTING"] = True
    return web.app.test_client()

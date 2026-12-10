"""Stores: per-repo isolation and path safety (FR-8.4), hybrid retrieval (FR-3.3),
graph flow/impact (FR-5.1, FR-5.2), citation metadata round-trip (FR-1.5)."""

import pytest

from app.ingest.chunk import CODE, TEXT, Chunk
from app.stores.bm25 import BM25Store, tokenize
from app.stores.graph import KIND_FUNCTION, KIND_TEMPLATE, KIND_URL, KIND_VIEW, CodeGraph, node_id
from app.stores.vector import VectorStore
from app.stores.workspace import Workspace, WorkspaceError

CHUNKS = [
    Chunk("app/views.py", "class ProductDetailView: def get(self): render detail", "class", CODE, 10, 30, symbol="app.views.ProductDetailView"),
    Chunk("app/basket.py", "def add_to_basket(request): basket.add(product)", "function", CODE, 1, 5, symbol="app.basket.add_to_basket"),
    Chunk("docs/index.md", "Installation guide for the sandbox site", "doc", TEXT, 1, 3),
]


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path, "repo1")
    w.create()
    (w.source_dir / "app").mkdir()
    (w.source_dir / "app" / "views.py").write_text("a\nb\nc\n", encoding="utf-8")
    return w


# ---- workspace ----

@pytest.mark.parametrize("bad", ["../x", "a/b!", "", "x" * 65])
def test_rejects_bad_repo_id(tmp_path, bad):
    with pytest.raises(WorkspaceError):
        Workspace(tmp_path, bad)


@pytest.mark.parametrize("bad", ["../../etc/passwd", "/etc/passwd", "C:/Windows/win.ini", "app/../../index/bm25.json"])
def test_resolve_blocks_escape(ws, bad):
    with pytest.raises(WorkspaceError):
        ws.resolve(bad)


def test_other_repo_not_reachable(tmp_path, ws):
    other = Workspace(tmp_path, "repo2")
    other.create()
    (other.source_dir / "secret.txt").write_text("x", encoding="utf-8")
    with pytest.raises(WorkspaceError):
        ws.resolve("../../repo2/source/secret.txt")


def test_read_lines_range(ws):
    assert ws.read_lines("app/views.py", 2, 3) == [(2, "b"), (3, "c")]
    assert ws.line_count("app/views.py") == 3
    assert ws.is_file("app/views.py") and not ws.is_file("nope.py")


# ---- chunk ----

def test_chunk_metadata_roundtrip():
    c = Chunk("a.py", "x", "function", CODE, 3, 9, symbol="a.f", metadata={"linked_to": "view:a.f"})
    back = Chunk.from_metadata(c.text, c.to_metadata())
    assert back == c and back.id == c.id and back.citation == "a.py:3-9"


# ---- bm25 ----

def test_tokenize_splits_identifiers():
    tokens = tokenize("ProductDetailView add_to_basket")
    assert {"productdetailview", "product", "detail", "view", "add_to_basket", "basket"} <= set(tokens)


def test_bm25_search_filter_and_persist(ws):
    store = BM25Store(ws)
    store.build(CHUNKS)
    assert store.search("product detail")[0].chunk.symbol == "app.views.ProductDetailView"
    assert all(h.chunk.modality == TEXT for h in store.search("sandbox detail", filters={"modality": TEXT}))

    reloaded = BM25Store(ws)
    assert reloaded.load() and reloaded.count() == 3
    assert reloaded.search("basket")[0].retriever == "bm25"


def test_bm25_empty(ws):
    store = BM25Store(ws)
    assert not store.load()
    store.build([])
    assert store.search("anything") == []


# ---- vector ----

def test_vector_query_and_filter(ws):
    store = VectorStore(ws)
    store.add(CHUNKS, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    top = store.query([1, 0.1, 0], k=1)[0]
    assert top.chunk == CHUNKS[0] and top.retriever == "vector"
    assert [h.chunk.path for h in store.query([1, 0, 0], k=3, filters={"modality": TEXT})] == ["docs/index.md"]
    store.add(CHUNKS[:1], [[1, 0, 0]])  # re-ingest upserts, no duplicates
    assert store.count() == 3


# ---- graph ----

def test_graph_flow_impact_and_persist(ws):
    g = CodeGraph(ws)
    url = g.add_node(KIND_URL, "/product/<pk>/")
    view = g.add_node(KIND_VIEW, "app.views.ProductDetailView", path="app/views.py", start_line=10)
    tpl = g.add_node(KIND_TEMPLATE, "templates/detail.html")
    helper = node_id(KIND_FUNCTION, "app.utils.price")
    g.add_edge(url, view, "routes_to")
    g.add_edge(view, tpl, "renders")
    g.add_edge(view, helper, "calls")
    g.save()

    loaded = CodeGraph(ws)
    assert loaded.load()
    flow = loaded.trace(url, direction="out")
    assert {(e["source"], e["target"]) for e in flow} == {(url, view), (view, tpl), (view, helper)}
    assert {e["source"] for e in loaded.impact(helper)} == {view, url}
    assert loaded.find("ProductDetailView")[0]["id"] == view
    assert loaded.node(helper)["external"] is True

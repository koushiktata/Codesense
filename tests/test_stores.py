"""Stores read layer over a real pipeline index (the mini Oscar-style repo from test_ingest).

FR-3.3 hybrid retrieval, FR-3.4 code-aware tokens + filters, FR-3.5/3.6 safe line reads,
FR-4.1 cross-modal links, FR-5.1 flow, FR-5.2 impact, FR-8.4 per-repo isolation.
"""

import zipfile

import pytest

from app import stores
from app.ingest import pipeline
from app.ingest.embedder import HashEmbedder
from app.stores import IndexNotReady, WorkspaceError, WorkspaceManager, get_index
from app.stores.bm25 import tokenize
from tests.test_ingest import make_repo

VIEW = "symbol:oscar.apps.basket.views.BasketView"
TEMPLATE = "template:oscar/basket/basket.html"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from app import config
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    config.get_settings.cache_clear()
    stores._cache.clear()
    yield
    config.get_settings.cache_clear()


@pytest.fixture
def root(tmp_path):
    repo = make_repo(tmp_path / "src")
    zpath = tmp_path / "repo.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for p in repo.rglob("*"):
            if p.is_file():
                zf.write(p, f"mini-oscar/{p.relative_to(repo).as_posix()}")
    manager = WorkspaceManager(tmp_path / "ws")
    manifest = pipeline.ingest("oscar1", zip_path=zpath, manager=manager, embedder=HashEmbedder())
    assert manifest["status"] == "completed", manifest
    return manager.root


@pytest.fixture
def index(root):
    return get_index("oscar1", root)


# ---- loading / isolation ----

def test_get_index_caches_and_rejects_unknown(root, index):
    assert get_index("oscar1", root) is index
    assert len(index.chunks) == index.manifest["chunks"]
    with pytest.raises(WorkspaceError):
        get_index("missing", root)
    with pytest.raises(WorkspaceError):
        get_index("../oscar1", root)


def test_not_ready_before_ingest(root):
    WorkspaceManager(root).create("empty")
    with pytest.raises(IndexNotReady):
        get_index("empty", root)


# ---- retrieval ----

def test_tokenize_splits_identifiers():
    assert {"basketview", "basket", "view", "get_voucher_form", "voucher", "form"} <= set(
        tokenize("BasketView.get_voucher_form"))


def test_vector_uses_chroma_and_matches_numpy(index):
    assert index.vector.backend == "chroma"
    chroma_hits = index.vector.search("basket voucher form", k=5)
    index.vector._collection = None  # force numpy fallback on the same vectors
    index.vector._matrix = __import__("numpy").load(index.workspace.index_dir / "embeddings.npy")
    numpy_hits = index.vector.search("basket voucher form", k=5)
    assert [h.chunk.id for h in chroma_hits][:3] == [h.chunk.id for h in numpy_hits][:3]


def test_bm25_finds_identifier_and_filters(index):
    top = index.bm25.search("get_voucher_form", k=3)
    assert top[0].chunk.symbol == "BasketView.get_voucher_form"
    logs = index.bm25.search("voucher", k=10, filters={"modality": "log"})
    assert logs and all(h.chunk.modality == "log" for h in logs)
    with pytest.raises(ValueError):
        index.bm25.search("x", filters={"text": "nope"})


def test_hybrid_search_fuses_both(index):
    hits = index.hybrid_search("voucher form in basket view", k=5, filters={"modality": "code"})
    assert hits and all(h.retriever == "hybrid" and h.chunk.modality == "code" for h in hits)
    assert any(h.chunk.symbol and "BasketView" in h.chunk.symbol for h in hits)


# ---- graph ----

def test_find_prefers_definitions(index):
    assert index.graph.find("BasketView")[0]["id"] == VIEW


def test_flow_url_to_view_to_template(index):
    edges = {(e["source"], e["target"]) for e in index.graph.flow("url:basket:summary")}
    assert ("url:basket:summary", "name:BasketView") in edges
    assert ("name:BasketView", VIEW) in edges
    assert (VIEW, TEMPLATE) in edges


def test_impact_reaches_url_and_callers(index):
    sources = {e["source"] for e in index.graph.impact(VIEW)}
    assert "url:basket:summary" in sources
    callers = {e["source"] for e in index.graph.impact("symbol:oscar.apps.basket.views.compute_total")}
    assert "symbol:oscar.apps.basket.views.BasketView.get_voucher_form" in callers


def test_graph_nodes_map_to_citable_chunks(index):
    assert index.graph.chunks_for(VIEW)[0].kind == "class"
    assert index.graph.chunks_for(TEMPLATE)[0].metadata["template"] == "oscar/basket/basket.html"
    assert index.graph.chunks_for("url:basket:summary")[0].kind == "url_map"


# ---- cross-modal ----

def test_linked_follows_image_to_template(index):
    img = next(c for c in index.chunks if c.modality == "image")
    relations = {rel for rel, _ in index.linked(img)}
    assert "depicts_template" in relations


# ---- workspace reads (citations) ----

def test_read_lines_matches_chunk_citation(index):
    chunk = next(c for c in index.chunks if c.symbol == "BasketView.get_voucher_form")
    lines = index.workspace.read_lines(chunk.path, chunk.start_line, chunk.end_line)
    assert lines[0][0] == chunk.start_line and "def get_voucher_form" in lines[0][1]
    assert index.workspace.is_file(chunk.path)


@pytest.mark.parametrize("bad", ["../../ws/oscar1/index/manifest.json", "/etc/passwd", "C:/Windows/win.ini",
                                 "images/../../index/manifest.json"])
def test_read_blocks_escape(index, bad):
    assert not index.workspace.is_file(bad)
    with pytest.raises(WorkspaceError):
        index.workspace.read_lines(bad)


def test_read_rejects_bad_range(index):
    path = index.chunks[0].path
    with pytest.raises(WorkspaceError):
        index.workspace.read_lines(path, 5, 2)

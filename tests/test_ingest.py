# Ingestion: walker, parsers (code, Django/Oscar, templates, docs, config, logs, JUnit, images),
# cross-modal linker, embeddings and the end-to-end pipeline on a mini Oscar-style repo.
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.ingest import pipeline
from app.ingest.embedder import HashEmbedder
from app.ingest.parsers.code import module_name, parse_python
from app.ingest.parsers.django_parser import parse_django, parse_template, ui_terms
from app.ingest.parsers.docs import parse_config, parse_doc
from app.ingest.parsers.logs import parse_junit, parse_log
from app.ingest.walker import classify, walk
from app.stores.workspace import WorkspaceManager

APPS = '''\
from django.urls import path, re_path
from oscar.core.application import OscarConfig
from oscar.core.loading import get_class


class BasketConfig(OscarConfig):
    label = 'basket'
    namespace = 'basket'

    def ready(self):
        self.summary_view = get_class('basket.views', 'BasketView')
        self.add_view = get_class('basket.views', 'BasketAddView')

    def get_urls(self):
        urls = [
            path('', self.summary_view.as_view(), name='summary'),
            re_path(r'^add/(?P<pk>\\d+)/$', self.add_view.as_view(), name='add'),
        ]
        return urls
'''

VIEWS = '''\
"""Basket views."""
from django.views import generic
from oscar.core.loading import get_class, get_model
from . import signals

BasketLineForm = get_class('basket.forms', 'BasketLineForm')
Basket = get_model('basket', 'Basket')


class BasketView(generic.ListView):
    """Show the basket."""
    template_name = 'oscar/basket/basket.html'
    form_class = BasketLineForm
    model = Basket

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ctx['voucher_form'] = self.get_voucher_form()
        return ctx

    def get_voucher_form(self):
        total = compute_total(self.request.basket)
        return total / 0


class BasketAddView(generic.FormView):
    def get_template_names(self):
        return ['oscar/basket/partials/add.html']


def compute_total(basket):
    return sum(line.price for line in basket.lines)
'''

FORMS = '''\
from django import forms
from oscar.core.loading import get_model

Line = get_model('basket', 'line')


class BasketLineForm(forms.ModelForm):
    class Meta:
        model = Line
        fields = ['quantity']
'''

TEMPLATE = '''\
{% extends "oscar/layout.html" %}
{% load i18n %}
{% block content %}
<h1>{% trans "Your basket" %}</h1>
<form action="{% url 'basket:summary' %}" method="post">
  {{ form.quantity }}
  <input type="text" name="code" placeholder="Voucher code">
  <button type="submit">{% trans "Apply voucher" %}</button>
  <a href="{% url 'checkout:index' %}">Proceed to checkout</a>
</form>
{% include "oscar/basket/partials/basket_totals.html" %}
{% endblock %}
'''

LOG = '''\
2026-12-01 10:00:00 INFO Starting server
2026-12-01 10:00:05 ERROR Internal Server Error: /basket/
Traceback (most recent call last):
  File "/srv/app/src/oscar/apps/basket/views.py", line 18, in get_context_data
    ctx['voucher_form'] = self.get_voucher_form()
  File "/srv/app/src/oscar/apps/basket/views.py", line 23, in get_voucher_form
    return total / 0
ZeroDivisionError: division by zero
2026-12-01 10:00:06 INFO done
'''

JUNIT = '''<?xml version="1.0"?>
<testsuites><testsuite name="basket" tests="2" failures="1">
<testcase classname="tests.test_basket" name="test_ok" time="0.1"/>
<testcase classname="tests.test_basket" name="test_voucher" time="0.2">
<failure message="ZeroDivisionError: division by zero">Traceback (most recent call last):
  File "src/oscar/apps/basket/views.py", line 23, in get_voucher_form
    return total / 0
ZeroDivisionError: division by zero</failure></testcase>
</testsuite></testsuites>
'''

DOC_MD = '''# Basket

The `BasketView` renders the basket page.

## Vouchers

Vouchers are applied with `get_voucher_form`.
'''

DOC_RST = '''Checkout
========

Intro text.

Payment
-------

Details here.
'''


def make_repo(root: Path) -> Path:
    files = {
        "src/oscar/apps/basket/apps.py": APPS,
        "src/oscar/apps/basket/views.py": VIEWS,
        "src/oscar/apps/basket/forms.py": FORMS,
        "src/oscar/apps/basket/__init__.py": "",
        "src/oscar/apps/basket/migrations/0001_initial.py": "x = 1\n",
        "src/oscar/templates/oscar/basket/basket.html": TEMPLATE,
        "src/oscar/templates/oscar/checkout/payment.html": "<h1>{% trans \"Payment details\" %}</h1>\n<button>Place order</button>\n",
        "docs/basket.md": DOC_MD,
        "docs/checkout.rst": DOC_RST,
        "logs/server.log": LOG,
        "reports/junit.xml": JUNIT,
        "config/settings.yaml": "OSCAR_SHOP_NAME: Demo\nDEBUG: false\n",
        "broken.py": "def oops(:\n    pass\n",
        "node_modules/lib/index.js": "var a = 1;\n",
        "static/app.min.js": "var a=1;",
        "fonts/font.woff2": "binary",
    }
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    shots = root / "docs" / "screenshots"
    shots.mkdir(parents=True)
    Image.new("RGB", (64, 32), "white").save(shots / "basket_voucher_code.png")
    return root


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path / "repo")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No network: vision model disabled, hash embeddings."""
    from app import config
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


# --------------------------------------------------------------------------- walker


def test_walker_classifies_and_skips(repo):
    files, skipped = walk(repo)
    cats = {f.rel: f.category for f in files}
    assert cats["src/oscar/apps/basket/views.py"] == "python"
    assert cats["src/oscar/templates/oscar/basket/basket.html"] == "template"
    assert cats["docs/basket.md"] == "doc"
    assert cats["logs/server.log"] == "log"
    assert cats["reports/junit.xml"] == "junit"
    assert cats["config/settings.yaml"] == "config"
    assert cats["docs/screenshots/basket_voucher_code.png"] == "image"
    assert not any("migrations" in r or "node_modules" in r for r in cats)
    reasons = {s["path"]: s["reason"] for s in skipped}
    assert reasons["fonts/font.woff2"] == "unsupported"
    assert reasons["static/app.min.js"] == "unsupported"
    assert reasons["src/oscar/apps/basket/__init__.py"] == "empty"


def test_classify_special_names():
    assert classify("Dockerfile") == "config"
    assert classify("requirements.txt") == "config"
    assert classify("src/templates/email/body.txt") == "template"
    assert classify("README.txt") == "doc"
    assert classify("a.exe") is None
    assert classify("CHANGELOG.rst") == "doc"
    assert classify("docs/importing_a_catalogue.rst") == "doc"
    assert classify("catalogue.txt") == "doc"
    assert classify("build_log.txt") == "log"
    assert classify("ci/logs/run.txt") == "log"
    assert classify("server.log") == "log"


# --------------------------------------------------------------------------- code parser


def test_module_name():
    assert module_name("src/oscar/apps/basket/views.py") == "oscar.apps.basket.views"
    assert module_name("pkg/__init__.py") == "pkg"


def test_parse_python_chunks_and_edges():
    chunks, edges, tree = parse_python("src/oscar/apps/basket/views.py", VIEWS)
    by_sym = {c.symbol: c for c in chunks}
    view = by_sym["BasketView"]
    assert view.kind == "class" and view.start_line == 10
    assert view.metadata["bases"] == ["generic.ListView"]
    assert "get_voucher_form" in view.metadata["methods"]
    meth = by_sym["BasketView.get_voucher_form"]
    assert (meth.start_line, meth.end_line) == (21, 23)
    assert "return total / 0" in meth.text
    assert "compute_total" in meth.metadata["calls"]
    mod = by_sym["oscar.apps.basket.views"]
    assert mod.kind == "module" and "oscar.apps.basket.signals" in mod.metadata["imports"]
    assert ("module:oscar.apps.basket.views", "module:oscar.core.loading", "imports") in edges
    assert ("symbol:oscar.apps.basket.views.BasketView.get_voucher_form", "call:compute_total", "calls") in edges
    assert ("name:BasketView", "symbol:oscar.apps.basket.views.BasketView", "resolves_to") in edges
    # line ranges must match the source exactly (citations depend on it)
    lines = VIEWS.splitlines()
    for c in chunks:
        if c.kind == "function":
            assert c.text == "\n".join(lines[c.start_line - 1:c.end_line])


def test_parse_python_syntax_error_falls_back():
    chunks, edges, tree = parse_python("broken.py", "def oops(:\n    pass\n")
    assert tree is None and edges == []
    assert chunks and "parse_error" in chunks[0].metadata


def test_parser_never_executes_code(tmp_path):
    marker = tmp_path / "pwned"
    evil = f"open({str(marker)!r}, 'w').write('x')\nimport os\nos.system('echo pwned')\n"
    parse_python("evil.py", evil)
    assert not marker.exists()


# --------------------------------------------------------------------------- django parser


def test_django_oscar_urls_resolve_get_class_aliases():
    _, _, tree = parse_python("src/oscar/apps/basket/apps.py", APPS)
    chunks, edges = parse_django("src/oscar/apps/basket/apps.py", tree)
    assert ("url:basket:summary", "name:BasketView", "routes_to") in edges
    assert ("url:basket:add", "name:BasketAddView", "routes_to") in edges
    url_map = chunks[0]
    assert url_map.kind == "url_map"
    assert "basket:summary" in url_map.text and url_map.metadata["routes"][0]["view"] == "BasketView"


def test_django_views_templates_forms_models():
    _, _, tree = parse_python("src/oscar/apps/basket/views.py", VIEWS)
    _, edges = parse_django("src/oscar/apps/basket/views.py", tree)
    sym = "symbol:oscar.apps.basket.views.BasketView"
    assert (sym, "template:oscar/basket/basket.html", "renders") in edges
    assert (sym, "name:BasketLineForm", "uses_form") in edges
    assert (sym, "name:Basket", "uses_model") in edges
    assert ("symbol:oscar.apps.basket.views.BasketAddView", "template:oscar/basket/partials/add.html", "renders") in edges
    _, _, ftree = parse_python("src/oscar/apps/basket/forms.py", FORMS)
    _, fedges = parse_django("src/oscar/apps/basket/forms.py", ftree)
    assert ("symbol:oscar.apps.basket.forms.BasketLineForm", "name:line", "uses_model") in fedges


def test_function_view_urlpatterns():
    src = ("from django.urls import path\nfrom . import views\n"
           "urlpatterns = [path('home/', views.home, name='home')]\n"
           "def home(request):\n    return render(request, 'shop/home.html')\n")
    _, _, tree = parse_python("shop/urls.py", src)
    _, edges = parse_django("shop/urls.py", tree)
    assert ("url:home", "name:home", "routes_to") in edges


def test_parse_template_structure_and_ui_terms():
    chunks, edges = parse_template("src/oscar/templates/oscar/basket/basket.html", TEMPLATE)
    node = "template:oscar/basket/basket.html"
    assert (node, "template:oscar/layout.html", "extends") in edges
    assert (node, "template:oscar/basket/partials/basket_totals.html", "includes") in edges
    assert (node, "url:basket:summary", "links_to") in edges
    assert ("file:src/oscar/templates/oscar/basket/basket.html", node, "is_template") in edges
    terms = chunks[0].metadata["ui_terms"]
    for t in ["Your basket", "Apply voucher", "Voucher code", "quantity", "code", "Proceed to checkout"]:
        assert t in terms
    assert chunks[0].metadata["extends"] == "oscar/layout.html"


def test_ui_terms_dedupes():
    assert ui_terms('{% trans "Save" %}<button>Save</button>') == ["Save"]


# --------------------------------------------------------------------------- docs / config / logs


def test_parse_markdown_sections():
    chunks = parse_doc("docs/basket.md", DOC_MD)
    assert [c.symbol for c in chunks] == ["Basket", "Vouchers"]
    assert chunks[0].start_line == 1 and chunks[1].start_line == 5
    assert "BasketView" in chunks[0].metadata["mentions"]


def test_parse_rst_sections():
    chunks = parse_doc("docs/checkout.rst", DOC_RST)
    assert [c.symbol for c in chunks] == ["Checkout", "Payment"]
    assert chunks[1].start_line == 6


def test_parse_config_valid_and_invalid():
    ok = parse_config("settings.yaml", "A: 1\nB: 2\n")
    assert ok[0].metadata["keys"] == ["A", "B"]
    bad = parse_config("x.json", "{not json")
    assert "parse_error" in bad[0].metadata and bad[0].kind == "config"
    tom = parse_config("pyproject.toml", "[tool.x]\na = 1\n")
    assert tom[0].metadata["keys"] == ["tool"]


def test_yaml_is_loaded_safely():
    chunks = parse_config("evil.yaml", "!!python/object/apply:os.system ['echo pwned']\n")
    assert "parse_error" in chunks[0].metadata


def test_parse_log_traceback():
    chunks = parse_log("logs/server.log", LOG)
    tb = next(c for c in chunks if c.kind == "traceback")
    assert tb.metadata["exception"] == "ZeroDivisionError"
    assert tb.metadata["message"] == "division by zero"
    assert (tb.start_line, tb.end_line) == (2, 8)
    assert "Internal Server Error: /basket/" in tb.text
    assert tb.metadata["frames"][-1] == {"file": "/srv/app/src/oscar/apps/basket/views.py", "line": 23, "func": "get_voucher_form"}
    other = parse_log("a.log", "\n".join(["INFO ok"] * 10 + ["CRITICAL db down"] + ["INFO ok"] * 10))
    assert [(c.kind, c.start_line, c.end_line) for c in other] == [("log", 9, 13)]
    assert parse_log("b.log", "INFO fine\n")[0].kind == "log"


def test_parse_junit():
    chunks = parse_junit("reports/junit.xml", JUNIT)
    assert chunks[0].kind == "test_summary" and chunks[0].metadata == {"tests": 2, "failed": 1}
    case = chunks[1]
    assert case.kind == "test_case" and case.symbol == "tests.test_basket.test_voucher"
    assert case.metadata["frames"][0]["line"] == 23
    assert parse_junit("x.xml", "<root/>") is None
    assert parse_junit("x.xml", "<<not xml") is None


# --------------------------------------------------------------------------- end-to-end pipeline


def test_pipeline_end_to_end_from_zip(repo, tmp_path):
    zpath = tmp_path / "repo.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for p in repo.rglob("*"):
            if p.is_file():
                zf.write(p, f"mini-oscar/{p.relative_to(repo).as_posix()}")
    manager = WorkspaceManager(tmp_path / "ws")
    seen = []
    manifest = pipeline.ingest("oscar1", zip_path=zpath, manager=manager,
                               on_status=lambda s, i: seen.append(s), embedder=HashEmbedder())
    assert manifest["status"] == "completed", manifest
    assert seen[0] == "fetching" and seen[-1] == "completed"
    assert {"parsing", "linking", "embedding", "indexing"} <= set(seen)
    assert manifest["source"]["source_type"] == "zip"
    assert manifest["source_root"] == "repo/mini-oscar"
    assert manifest["files_by_category"]["image"] == 1
    assert manifest["parse_errors"] == []
    assert manifest["embedding_model"] == "hash"
    assert manifest["cross_modal_links"] > 0

    ws = manager.get("oscar1")
    chunks, vectors, graph = pipeline.load_index(ws)
    assert len(chunks) == vectors.shape[0] == manifest["chunks"]
    assert vectors.shape[1] == 384
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert len({c.id for c in chunks}) == len(chunks)
    kinds = {c.kind for c in chunks}
    assert {"function", "class", "module", "url_map", "template", "doc_section", "config",
            "traceback", "test_case", "image", "text"} <= kinds

    # metadata preserved: every chunk cites a real file + valid line range
    root = ws.path / manifest["source_root"]
    for c in chunks:
        if c.modality != "image":
            n = len((root / c.path).read_text(encoding="utf-8").splitlines())
            assert 1 <= c.start_line <= c.end_line <= n, (c.path, c.start_line, c.end_line)

    # Graph: URL -> view class -> template
    view = "symbol:oscar.apps.basket.views.BasketView"
    assert graph.has_edge("url:basket:summary", "name:BasketView")
    assert graph.has_edge("name:BasketView", view)
    assert graph.has_edge(view, "template:oscar/basket/basket.html")

    by_id = {c.id: c for c in chunks}
    # Cross-modal: screenshot -> template -> view
    img = next(c for c in chunks if c.kind == "image")
    targets = {link["relation"]: link["target"] for link in img.metadata["links"]}
    assert by_id[targets["depicts_template"]].metadata["template"] == "oscar/basket/basket.html"
    assert targets["depicts_view"] == view
    # Cross-modal: traceback + failing test -> exact code chunk
    for kind in ("traceback", "test_case"):
        c = next(c for c in chunks if c.kind == kind)
        hit = [by_id[link["target"]] for link in c.metadata["links"] if link["relation"] == "trace_frame"]
        assert any(h.symbol == "BasketView.get_voucher_form" for h in hit)
    # docs -> code
    doc = next(c for c in chunks if c.kind == "doc_section" and c.symbol == "Basket")
    assert any(by_id[link["target"]].symbol == "BasketView" for link in doc.metadata["links"])

    assert json.loads((ws.path / "index" / "status.json").read_text())["status"] == "completed"
    if manifest["chroma"]:
        from app.stores.vector import chroma_client
        col = chroma_client(ws.path / "index" / "chroma").get_collection("repo_oscar1")
        assert col.count() == len(chunks)


def test_pipeline_includes_uploaded_images(repo, tmp_path):
    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("withimg")
    Image.new("RGB", (10, 10)).save(ws.images_dir / "checkout_error.png")
    zpath = tmp_path / "r.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(repo / "src/oscar/apps/basket/views.py", "views.py")
    manifest = pipeline.ingest("withimg", zip_path=zpath, manager=manager, embedder=HashEmbedder())
    assert manifest["status"] == "completed"
    chunks, _, _ = pipeline.load_index(ws)
    assert any(c.path == "images/checkout_error.png" for c in chunks)


def test_pipeline_reports_fetch_failure(tmp_path):
    manager = WorkspaceManager(tmp_path / "ws")
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        info = zipfile.ZipInfo("x")
        info.filename = "../evil.py"
        zf.writestr(info, "x")
    seen = []
    m = pipeline.ingest("bad1", zip_path=bad, manager=manager, on_status=lambda s, i: seen.append(s))
    assert m["status"] == "failed" and "traversal" in m["error"].lower()
    assert seen[-1] == "failed"
    m2 = pipeline.ingest("bad2", url="https://evil.com/a/b", manager=manager)
    assert m2["status"] == "failed" and "github" in m2["error"].lower()
    m3 = pipeline.ingest("bad3", manager=manager)
    assert m3["status"] == "failed"


def test_one_bad_file_does_not_abort(repo, tmp_path, monkeypatch):
    real = pipeline.parse_doc

    def boom(path, text):
        if path.endswith("basket.md"):
            raise RuntimeError("boom")
        return real(path, text)

    monkeypatch.setattr(pipeline, "parse_doc", boom)
    m = pipeline.build_index(repo, tmp_path / "idx", "r1", embedder=HashEmbedder())
    assert m["parse_errors"][0]["path"] == "docs/basket.md"
    assert m["chunks"] > 0


def test_hash_embedder_similarity():
    e = HashEmbedder()
    v = e.encode(["basket voucher form", "voucher form for basket", "payment gateway timeout"])
    assert v[0] @ v[1] > v[0] @ v[2]

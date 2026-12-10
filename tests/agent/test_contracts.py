"""Integration-contract validation.

The behavioural tests take implementations through fixtures so the same suite
can later be pointed at the real stores (``app/stores/*``, ``app/db.py``)
once teammates merge them.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.agent.contracts import (
    AgentDependencies,
    AgentRequest,
    AgentResponse,
    AgentResultRecord,
    Citation,
    CodeGraphStore,
    ContractViolationError,
    GraphResult,
    ImageData,
    ImageRef,
    ImageStore,
    KeywordRetriever,
    Modality,
    RequestMode,
    ResultStore,
    RetrievedChunk,
    VectorRetriever,
    WorkspaceReader,
    contract_problems,
    validate_dependencies,
)
from tests.agent.conftest import OTHER_REPO, REPO


# --------------------------------------------------------------------------- #
# Protocol conformance
# --------------------------------------------------------------------------- #
def test_mock_dependencies_satisfy_all_protocols(deps: AgentDependencies) -> None:
    validate_dependencies(deps)  # does not raise
    assert isinstance(deps.vector, VectorRetriever)
    assert isinstance(deps.keyword, KeywordRetriever)
    assert isinstance(deps.graph, CodeGraphStore)
    assert isinstance(deps.workspace, WorkspaceReader)
    assert isinstance(deps.images, ImageStore)
    assert isinstance(deps.results, ResultStore)


def test_nonconforming_dependencies_are_reported(deps: AgentDependencies) -> None:
    class NotAStore:
        pass

    broken = AgentDependencies(
        vector=NotAStore(), keyword=deps.keyword, graph=NotAStore(),  # type: ignore[arg-type]
        workspace=deps.workspace, images=deps.images, results=deps.results,
    )
    with pytest.raises(ContractViolationError) as exc:
        validate_dependencies(broken)
    assert "vector" in str(exc.value) and "graph" in str(exc.value)
    assert "keyword" not in str(exc.value)


PROTOCOL_FIELDS = [
    ("vector", VectorRetriever), ("keyword", KeywordRetriever),
    ("graph", CodeGraphStore), ("workspace", WorkspaceReader),
    ("images", ImageStore), ("results", ResultStore),
]


@pytest.mark.parametrize("field,protocol", PROTOCOL_FIELDS)
def test_mock_signatures_match_protocols(deps, field, protocol) -> None:
    assert contract_problems(getattr(deps, field), protocol) == []


# Variants of VectorRetriever.query(repo_id, text, k) ------------------------ #
class _WrongName:
    def query(self, repo_id, question, k): ...


class _MissingParam:
    def query(self, repo_id, text): ...


class _ExtraRequired:
    def query(self, repo_id, text, k, collection): ...


class _PositionalOnly:
    def query(self, repo_id, text, k, /): ...


class _WrongOrder:
    def query(self, text, repo_id, k): ...


class _KeywordOnly:
    def query(self, repo_id, *, text, k): ...


class _NotCallable:
    query = "nope"


class _ExtraOptional:
    def query(self, repo_id, text, k, where=None): ...


class _Variadic:
    def query(self, *args, **kwargs): ...


@pytest.mark.parametrize("impl,fragment", [
    (_WrongName(), "missing parameter 'text'"),
    (_MissingParam(), "missing parameter 'k'"),
    (_ExtraRequired(), "unexpected parameter(s): collection"),
    (_PositionalOnly(), "must accept keywords"),
    (_WrongOrder(), "must be in order"),
    (_KeywordOnly(), "must accept positional use"),
    (_NotCallable(), "missing method query()"),
    (object(), "missing method query()"),
])
def test_signature_violations_detected(impl, fragment) -> None:
    problems = contract_problems(impl, VectorRetriever)
    assert any(fragment in p for p in problems), problems


@pytest.mark.parametrize("impl", [_ExtraOptional(), _Variadic()])
def test_compatible_signatures_accepted(impl) -> None:
    assert contract_problems(impl, VectorRetriever) == []


def test_validate_dependencies_reports_signature_errors(deps) -> None:
    broken = AgentDependencies(
        vector=_WrongOrder(), keyword=deps.keyword, graph=deps.graph,  # type: ignore[arg-type]
        workspace=deps.workspace, images=deps.images, results=deps.results,
    )
    with pytest.raises(ContractViolationError, match=r"vector \(_WrongOrder vs VectorRetriever\)"):
        validate_dependencies(broken)


# --------------------------------------------------------------------------- #
# Record validation
# --------------------------------------------------------------------------- #
def test_citation_shape_validation() -> None:
    Citation(path="a.py", start_line=3, end_line=3)
    with pytest.raises(ValidationError):
        Citation(path="a.py", start_line=5, end_line=4)
    with pytest.raises(ValidationError):
        Citation(path="a.py", start_line=0, end_line=1)
    with pytest.raises(ValidationError):
        Citation(path="", start_line=1, end_line=1)


def test_records_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Citation(path="a.py", start_line=1, end_line=1, line=1)  # type: ignore[call-arg]


def test_chunk_to_citation() -> None:
    chunk = RetrievedChunk(chunk_id="c", path="a.py", start_line=2, end_line=8,
                           kind="function", modality=Modality.CODE, text="...",
                           score=0.5, source="hybrid")
    assert chunk.to_citation() == Citation(path="a.py", start_line=2, end_line=8,
                                           chunk_id="c", modality=Modality.CODE)


# --------------------------------------------------------------------------- #
# Behavioural contract (reusable against real implementations)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("attr,source", [("vector", "vector"), ("keyword", "bm25")])
def test_retrievers_respect_repo_scope_k_and_source(deps, attr, source) -> None:
    retriever = getattr(deps, attr)
    hits = list(retriever.query(REPO, "login form", k=5))
    assert hits and all(isinstance(h, RetrievedChunk) for h in hits)
    assert all(h.source == source for h in hits)
    assert len(hits) <= 5
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert retriever.query(REPO, "login form", k=5) == retriever.query(
        repo_id=REPO, text="login form", k=5)  # keyword calls behave the same
    assert all(h.path != "secret.py" for h in hits)  # never another repo's data
    assert len(retriever.query(REPO, "login", k=0)) == 0
    assert retriever.query("unknown-repo", "login", k=5) == []


def test_graph_traversal(deps) -> None:
    assert len(deps.graph.find_nodes(REPO, "login", limit=2)) == 2
    assert deps.graph.find_nodes(OTHER_REPO, "login", limit=5) == []
    out = deps.graph.neighbors(REPO, "url:/login", relation=None, direction="out", depth=2)
    assert {n.node_id for n in out.nodes} == {"url:/login", "app.views.login",
                                              "tpl:login.html"}
    one_hop = deps.graph.neighbors(REPO, "url:/login", None, "out", depth=1)
    assert {e.relation for e in one_hop.edges} == {"routes_to"}
    assert isinstance(out, GraphResult) and out.root_ids == ("url:/login",)
    returned = {n.node_id for n in out.nodes}
    assert all(e.source in returned and e.target in returned for e in out.edges)
    assert deps.graph.neighbors(REPO, "url:/login", None, "out", depth=0).edges == ()
    incoming = deps.graph.neighbors(REPO, "tpl:login.html", "renders", "in", depth=1)
    assert {n.node_id for n in incoming.nodes} == {"tpl:login.html", "app.views.login"}
    assert deps.graph.neighbors(OTHER_REPO, "url:/login", None, "both", 1).nodes == ()


def test_workspace_reader(deps) -> None:
    ws = deps.workspace
    assert ws.file_exists(REPO, "app/views.py")
    assert not ws.file_exists(REPO, "secret.py")          # other repo's file
    assert not ws.file_exists(REPO, "../repo-2/secret.py")
    assert ws.line_count(REPO, "app/views.py") == 3
    assert ws.read_lines(REPO, "app/views.py", 2, 2).strip() == "form = LoginForm()"
    assert ws.read_lines(REPO, "app/views.py", 1, 3).count("\n") == 2  # inclusive
    with pytest.raises(FileNotFoundError):
        ws.line_count(REPO, "missing.py")
    with pytest.raises(FileNotFoundError):
        ws.read_lines(REPO, "missing.py", 1, 1)
    for start, end in [(0, 1), (3, 2), (1, 4)]:
        with pytest.raises(ValueError):
            ws.read_lines(REPO, "app/views.py", start, end)


def test_image_store(deps) -> None:
    [ref] = deps.images.find_images(REPO, "login screenshot", k=3)
    assert isinstance(ref, ImageRef) and ref.linked_paths == ("app/views.py",)
    assert deps.images.find_images(OTHER_REPO, "login screenshot", k=3) == []
    data = deps.images.load_image(REPO, ref.image_id)
    assert isinstance(data, ImageData) and data.image_id == ref.image_id
    assert data.mime_type == "image/png" and data.content.startswith(b"\x89PNG")
    with pytest.raises(FileNotFoundError):
        deps.images.load_image(OTHER_REPO, ref.image_id)


def test_result_store_round_trip(deps) -> None:
    req = AgentRequest(repo_id=REPO, query="q", mode=RequestMode.CHAT)
    resp = AgentResponse(repo_id=REPO, mode=RequestMode.CHAT, provider=None,
                         answer="none", verified=False)
    record = AgentResultRecord(user_id="u1", request=req, response=resp,
                               created_at=datetime.now(UTC))
    result_id = deps.results.save_result(record)
    assert isinstance(result_id, str) and result_id
    assert deps.results.saved == [record]


def test_agent_response_round_trips_json() -> None:
    resp = AgentResponse(
        repo_id=REPO, mode=RequestMode.ANALYZE, provider="groq", answer="ok",
        citations=(Citation(path="a.py", start_line=1, end_line=2),), verified=True,
        evaluation_score=0.9, provider_errors={"openai": "Timeout"},
    )
    assert AgentResponse.model_validate_json(resp.model_dump_json()) == resp

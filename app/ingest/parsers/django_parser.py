"""Django parser: URL pattern -> view -> form/model/template edges, and template structure + UI text.

Handles Django Oscar's dynamic loading (get_class / get_model aliases, app-config get_urls + namespace).
"""

from __future__ import annotations

import ast
import re

from app.ingest.chunk import Chunk, window_chunks
from app.ingest.parsers.code import Edge, module_name

URL_FUNCS = {"path", "re_path", "url"}
TEMPLATE_RE = re.compile(r"^[\w./-]+\.(html|txt)$")


def _str(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _loaded_class(node) -> str | None:
    """get_class('catalogue.views', 'ProductDetailView') / get_model('catalogue', 'Product') -> class name."""
    if isinstance(node, ast.Call):
        f = node.func
        fname = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
        if fname in {"get_class", "get_model"} and len(node.args) >= 2 and _str(node.args[1]):
            return _str(node.args[1])
    return None


def _view_name(node, aliases: dict[str, str]) -> str | None:
    """Unwrap X.as_view(), views.X, self.x_view, include(...) into a view/class name."""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "as_view":
            return _view_name(node.func.value, aliases)
        if isinstance(node.func, ast.Name) and node.func.id == "include":
            return None
        loaded = _loaded_class(node)
        if loaded:
            return loaded
        return _view_name(node.func, aliases)
    if isinstance(node, ast.Attribute):
        return aliases.get(node.attr, node.attr)
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    return None


def _class_name(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return _loaded_class(node)


def parse_django(path: str, tree: ast.Module) -> tuple[list[Chunk], list[Edge]]:
    mod = module_name(path)
    edges: list[Edge] = []
    aliases: dict[str, str] = {}
    for n in ast.walk(tree):  # x = get_class(...), self.x = get_class(...)
        if isinstance(n, ast.Assign) and (loaded := _loaded_class(n.value)):
            for t in n.targets:
                name = t.id if isinstance(t, ast.Name) else getattr(t, "attr", None)
                if name:
                    aliases[name] = loaded

    routes = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)] + [tree]:
        is_module = cls is tree
        namespace = None
        body = cls.body
        sym = None if is_module else f"symbol:{mod}.{cls.name}"
        for item in body:
            if isinstance(item, ast.Assign) and not is_module:
                tname = getattr(item.targets[0], "id", None)
                value = item.value
                if tname == "namespace" and _str(value):
                    namespace = _str(value)
                elif tname == "template_name" and _str(value):
                    edges.append((sym, f"template:{_str(value)}", "renders"))
                elif tname in {"form_class", "formset_class"} and (c := _class_name(value)):
                    edges.append((sym, f"name:{aliases.get(c, c)}", "uses_form"))
                elif tname == "model" and (c := _class_name(value)):
                    edges.append((sym, f"name:{aliases.get(c, c)}", "uses_model"))
            if isinstance(item, ast.ClassDef) and item.name == "Meta" and sym:
                for m in item.body:
                    if isinstance(m, ast.Assign) and getattr(m.targets[0], "id", None) == "model":
                        if c := _class_name(m.value):
                            edges.append((sym, f"name:{aliases.get(c, c)}", "uses_model"))
        if not is_module:
            # Template names used anywhere in the class (get_template_names, render(), etc.)
            for n in ast.walk(cls):
                if (s := _str(n)) and TEMPLATE_RE.match(s) and "/" in s:
                    edges.append((sym, f"template:{s}", "renders"))
        # URL patterns: only direct calls inside this scope (classes handle their own get_urls)
        scope_nodes = ast.walk(cls) if not is_module else (
            n for stmt in tree.body if not isinstance(stmt, ast.ClassDef) for n in ast.walk(stmt))
        for n in scope_nodes:
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) in URL_FUNCS and len(n.args) >= 2:
                route = _str(n.args[0]) or ""
                view = _view_name(n.args[1], aliases)
                name = next((_str(k.value) for k in n.keywords if k.arg == "name"), None)
                full = f"{namespace}:{name}" if namespace and name else name or route
                routes.append((n.lineno, route, view, full))
                if view:
                    edges.append((f"url:{full}", f"name:{view}", "routes_to"))

    edges = [e for e in edges if e[0]]
    chunks = []
    if routes:
        routes.sort()
        text = "\n".join(f"{full or '?'}  {route!r} -> {view or 'include'}" for _, route, view, full in routes)
        chunks.append(Chunk(path, routes[0][0], routes[-1][0], "url_map", "code",
                            f"URL patterns in {mod}:\n{text}", f"{mod}.urls", "python",
                            {"routes": [{"line": ln, "route": r, "view": v, "name": f} for ln, r, v, f in routes]}))
    return chunks, edges


# --------------------------------------------------------------------------- templates

TAG_RE = re.compile(r"{%\s*(extends|include)\s+['\"]([^'\"]+)['\"]")
URL_TAG_RE = re.compile(r"{%\s*url\s+['\"]([^'\"]+)['\"]")
TRANS_RE = re.compile(r"{%\s*(?:trans|translate)\s+['\"]([^'\"]+)['\"]")
BLOCKTRANS_RE = re.compile(r"{%\s*(?:blocktrans|blocktranslate)[^%]*%}(.*?){%\s*end", re.S)
TEXT_TAG_RE = re.compile(r"<(button|label|h[1-4]|a|th|legend|option)\b[^>]*>([^<{]{2,80})<", re.I)
ATTR_RE = re.compile(r"\b(placeholder|title|alt|aria-label)=['\"]([^'\"{]{2,80})['\"]", re.I)
FIELD_RE = re.compile(r"{{\s*form\.(\w+)|\bname=['\"](\w+)['\"]")


def template_name(path: str) -> str:
    return path.split("templates/", 1)[1] if "templates/" in path else path


def ui_terms(text: str) -> list[str]:
    terms = TRANS_RE.findall(text) + [m.strip() for m in BLOCKTRANS_RE.findall(text)]
    terms += [m[1].strip() for m in TEXT_TAG_RE.findall(text)] + [m[1] for m in ATTR_RE.findall(text)]
    terms += [a or b for a, b in FIELD_RE.findall(text)]
    seen, out = set(), []
    for t in terms:
        t = " ".join(t.split())
        if t and len(t) <= 80 and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:60]


def parse_template(path: str, text: str) -> tuple[list[Chunk], list[Edge]]:
    name = template_name(path)
    node = f"template:{name}"
    edges: list[Edge] = [(f"file:{path}", node, "is_template")]
    edges += [(node, f"template:{t}", "extends" if kind == "extends" else "includes") for kind, t in TAG_RE.findall(text)]
    edges += [(node, f"url:{u}", "links_to") for u in dict.fromkeys(URL_TAG_RE.findall(text))]
    extends = next((t for k, t in TAG_RE.findall(text) if k == "extends"), None)
    chunks = window_chunks(path, text, "template", "code", language="html", size=80, overlap=10,
                           symbol=name, metadata={"template": name, "extends": extends})
    for c in chunks:
        c.metadata["ui_terms"] = ui_terms(c.text)
    return chunks, edges

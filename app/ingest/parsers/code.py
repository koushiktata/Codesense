"""Python parser (ast only, code is never imported or run): functions, classes, imports, calls."""

from __future__ import annotations

import ast

from app.ingest.chunk import Chunk, window_chunks

Edge = tuple[str, str, str]  # (source node, target node, relation)
MAX_FUNC_LINES = 150


def module_name(path: str) -> str:
    mod = path[:-3] if path.endswith(".py") else path
    parts = [p for p in mod.split("/") if p]
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _name(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _calls(node: ast.AST) -> list[str]:
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name and name not in out:
                out.append(name)
    return out


def _imports(tree: ast.Module, mod: str, is_pkg: bool) -> list[str]:
    out = []
    pkg = mod.split(".") if is_pkg else mod.split(".")[:-1]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:  # resolve relative import against this module's package
                parts = pkg[: len(pkg) - (n.level - 1)]
                base = ".".join(parts + ([base] if base else []))
            if n.module is None:  # "from . import x": x is a module
                out += [f"{base}.{a.name}" if base else a.name for a in n.names]
            else:
                out.append(base)
    return sorted({i for i in out if i})


def parse_python(path: str, text: str) -> tuple[list[Chunk], list[Edge], ast.Module | None]:
    lines = text.splitlines()
    mod = module_name(path)
    try:
        tree = ast.parse(text, filename=path)
    except (SyntaxError, ValueError) as exc:
        return window_chunks(path, text, "text", "code", language="python",
                             metadata={"parse_error": str(exc)[:200]}), [], None

    file_node = f"file:{path}"
    edges: list[Edge] = [(file_node, f"module:{mod}", "defines")]
    imports = _imports(tree, mod, path.endswith("__init__.py"))
    edges += [(f"module:{mod}", f"module:{i}", "imports") for i in imports]
    chunks: list[Chunk] = []

    def seg(a: int, b: int) -> str:
        return "\n".join(lines[a - 1:b])

    def add_func(node, qual: str):
        end = node.end_lineno or node.lineno
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        meta = {"calls": _calls(node), "decorators": [_name(d) for d in node.decorator_list],
                "doc": (ast.get_docstring(node) or "").split("\n")[0], "module": mod}
        sym_node = f"symbol:{mod}.{qual}"
        edges.append((file_node, sym_node, "defines"))
        edges.extend((sym_node, f"call:{c}", "calls") for c in meta["calls"])
        if end - start + 1 > MAX_FUNC_LINES:
            chunks.extend(window_chunks(path, seg(start, end), "function", "code", language="python",
                                        size=MAX_FUNC_LINES, overlap=10, start=start, symbol=qual, metadata=meta))
        else:
            chunks.append(Chunk(path, start, end, "function", "code", seg(start, end), qual, "python", meta))

    def add_class(node: ast.ClassDef, prefix: str = ""):
        qual = f"{prefix}{node.name}"
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        end = node.end_lineno or node.lineno
        bases = [_name(b) for b in node.bases]
        sym_node = f"symbol:{mod}.{qual}"
        edges.append((file_node, sym_node, "defines"))
        edges.append((f"name:{node.name}", sym_node, "resolves_to"))  # lets get_class()/URL names reach the class
        edges.extend((sym_node, f"name:{b.split('.')[-1]}", "inherits") for b in bases)
        # Class summary: header, docstring, class attributes and method signatures (bodies get own chunks).
        summary = [lines[node.lineno - 1]]
        methods = []
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.append(item.name)
                summary.append(lines[item.lineno - 1])
                add_func(item, f"{qual}.{item.name}")
            elif isinstance(item, ast.ClassDef):
                summary.append(seg(item.lineno, item.end_lineno or item.lineno))
            else:
                summary.append(seg(item.lineno, item.end_lineno or item.lineno))
        meta = {"bases": bases, "methods": methods, "doc": (ast.get_docstring(node) or "").split("\n")[0], "module": mod}
        chunks.append(Chunk(path, start, end, "class", "code", "\n".join(summary), qual, "python", meta))

    top_lines: list[int] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add_func(node, node.name)
        elif isinstance(node, ast.ClassDef):
            add_class(node)
        else:
            top_lines.extend(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    if top_lines:
        meta = {"imports": imports, "module": mod, "doc": (ast.get_docstring(tree) or "").split("\n")[0]}
        for i in range(0, len(top_lines), 120):
            group = top_lines[i:i + 120]
            body = "\n".join(lines[n - 1] for n in group)
            if body.strip():
                chunks.append(Chunk(path, group[0], group[-1], "module", "code", body, mod, "python", dict(meta)))
    return chunks, edges, tree


def parse_text_code(path: str, text: str) -> list[Chunk]:
    lang = path.rsplit(".", 1)[-1].lower() if "." in path else None
    return window_chunks(path, text, "text", "code", language=lang)

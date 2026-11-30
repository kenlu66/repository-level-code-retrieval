"""Deterministic pre-fix Python summaries, independent of issue/patch labels."""

import ast
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

SUMMARY_VERSION = "ast-v1"
MAX_DOCSTRING_CHARS = 2000


@dataclass(frozen=True)
class FileSummary:
    path: str
    text: str
    parse_status: str
    source_sha256: str
    version: str = SUMMARY_VERSION


def summarize_file(path: str, source: str, *, policy: str = SUMMARY_VERSION) -> FileSummary:
    """Keep paths, docstrings, classes and signatures, never function bodies.

    Legacy syntax unsupported by the host Python falls back to path-only. This
    deliberately avoids silently changing candidates or inserting full code.
    Token-budget truncation belongs to the eventual paired model tokenizer.
    """
    if policy not in (SUMMARY_VERSION, "structure-v2"):
        raise ValueError(f"Unknown summary policy: {policy}")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    lines = [path]
    docs = []
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        if policy == "structure-v2":
            headers = [match.group(0).strip()[:160] for match in re.finditer(
                r"(?m)^[ \t]*(?:class|def|async[ \t]+def)[ \t]+[A-Za-z_]\w*[^\r\n]*", source
            )][:12]
            if headers:
                return FileSummary(path, "\n".join(lines + headers), "fallback_lexical_headers",
                                   digest, policy)
        return FileSummary(path, path, "fallback_path_only", digest, policy)

    def visit(node: ast.AST, scope: str = "") -> None:
        if isinstance(node, ast.ClassDef):
            name = f"{scope}{node.name}"
            bases = ", ".join(ast.unparse(base) for base in node.bases)
            lines.append(f"class {name}({bases})")
            next_scope = name + "."
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = f"{scope}{node.name}"
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            annotation = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            lines.append(f"{prefix} {name}({ast.unparse(node.args)}){annotation}")
            next_scope = name + "."
        else:
            next_scope = scope
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node)
            if doc:
                if policy == SUMMARY_VERSION:
                    lines.append(doc[:MAX_DOCSTRING_CHARS])
                else:
                    docs.append(" ".join(doc.split())[:160])
        for child in ast.iter_child_nodes(node):
            visit(child, next_scope)

    visit(tree)
    if policy == "structure-v2":
        declarations = lines[1:]
        # Sample across the full file rather than spending the prefix on one class.
        if len(declarations) > 12:
            declarations = [declarations[i * (len(declarations) - 1) // 11] for i in range(12)]
        lines = [path, *(item[:120] for item in declarations), *docs[:3]]
    return FileSummary(path, "\n".join(lines), "ok", digest, policy)


def cached_summary(
    repo: str, commit: str, path: str, source: str, cache_dir: Path | None = None,
) -> FileSummary:
    """Cache by repository, snapshot, path, source hash and summary version."""
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    identity = [repo, commit, path, source_hash, SUMMARY_VERSION]
    key = hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()
    target = cache_dir / f"{key}.json" if cache_dir is not None else None
    if target is not None and target.is_file():
        value = json.loads(target.read_text(encoding="utf-8"))
        if value["identity"] != identity:
            raise ValueError(f"Summary cache identity mismatch: {target}")
        return FileSummary(**value["summary"])
    result = summarize_file(path, source)
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps({"identity": identity, "summary": asdict(result)}, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(target)
    return result

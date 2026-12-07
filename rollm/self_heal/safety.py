"""AST-based static safety verifier for ROLLM self-modifying code."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set


FORBIDDEN_IMPORTS: Set[str] = {
    "subprocess",
    "shutil",
    "socket",
    "ctypes",
    "multiprocessing",
    "pty",
    "pickle",
    "urllib",
    "http",
    "requests",
    "httpx",
}

FORBIDDEN_CALLS: Set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
}


@dataclass
class SafetyReport:
    safe: bool
    syntax_ok: bool
    violations: List[str] = field(default_factory=list)
    line: Optional[int] = None


def validate_python_code_safety(
    source: str,
    target_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> SafetyReport:
    """Validate syntax, repo path containment, and disallow dangerous AST constructs."""
    violations: List[str] = []

    if target_path is not None and repo_root is not None:
        try:
            resolved_target = target_path.resolve()
            resolved_root = repo_root.resolve()
            resolved_target.relative_to(resolved_root)
        except ValueError:
            violations.append(
                f"Target path {target_path} escapes repository root {repo_root}"
            )

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return SafetyReport(
            safe=False,
            syntax_ok=False,
            violations=[f"SyntaxError at line {exc.lineno}: {exc.msg}"],
            line=exc.lineno,
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    violations.append(
                        f"Forbidden import '{alias.name}' at line {node.lineno}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in FORBIDDEN_IMPORTS:
                violations.append(
                    f"Forbidden from-import '{node.module}' at line {node.lineno}"
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(
                    f"Forbidden builtin call '{node.func.id}()' at line {node.lineno}"
                )
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                violations.append(
                    f"Forbidden attribute call '.{node.func.attr}()' at line {node.lineno}"
                )

    return SafetyReport(safe=len(violations) == 0, syntax_ok=True, violations=violations)

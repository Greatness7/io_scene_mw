"""Cheap, structured particle diagnostics shared by the Object panel and Node Editor."""

from __future__ import annotations

from typing import Any, Literal, NamedTuple

from . import graph, preview, simulation

Severity = Literal["ERROR", "WARNING"]


class Diagnostic(NamedTuple):
    severity: Severity
    message: str
    action: Literal["", "clear_import", "repair_controller", "assign_emitter", "mark_animated"] = ""


def _sentence(message: str) -> str:
    # Import and emitter problems start lowercase, because import also lists them after the object's
    # name in one console line.
    return message[:1].upper() + message[1:]


def _preview_diagnostic(prop: Any, graph_error: str) -> Diagnostic | None:
    problem = prop.preview_problem
    if not problem or problem == graph_error:
        return None

    # The source diagnostics already offer fixes for these failures. Refresh
    # can phrase them differently or combine several import problems into one.
    if prop.controller_present and prop.emitter is None and problem == preview.missing_emitter_error(prop):
        return None
    if prop.import_problem and problem.startswith(simulation.IMPORT_PROBLEM_PREFIX):
        return None

    if problem.endswith(preview.SOURCE_ONLY_WARNING):
        return Diagnostic("WARNING", problem)
    return Diagnostic("ERROR", problem)


def collect(ob: Any) -> list[Diagnostic]:
    """Collect active errors and warnings without hashing mesh geometry."""
    prop = ob.mw.particles
    items: list[Diagnostic] = []

    for part in prop.import_problem.splitlines():
        if part:
            items.append(Diagnostic("ERROR", _sentence(part), "clear_import"))

    if prop.controller_present and prop.emitter is None:
        message = _sentence(prop.emitter_problem) or "Assign an emitter object"
        items.append(Diagnostic("ERROR", message, "assign_emitter"))

    graph_error = ""
    try:
        graph.active_effects(ob)
    except ValueError as error:
        graph_error = str(error)
        action = "repair_controller" if isinstance(error, graph.ControllerError) else ""
        items.append(Diagnostic("ERROR", graph_error, action))

    if prop.controller_present and simulation.needs_animated_root(ob):
        items.append(Diagnostic("WARNING", "No ancestor is marked Animated", "mark_animated"))

    if preview.SUPPORTED and (diagnostic := _preview_diagnostic(prop, graph_error)):
        items.append(diagnostic)

    return items


class Summary(NamedTuple):
    label: str
    icon: str
    has_errors: bool


def summary(items: list[Diagnostic]) -> Summary:
    """Return `(label, icon, has_errors)` for the compact header and panel buttons."""
    errors = sum(1 for item in items if item.severity == "ERROR")
    warnings = sum(1 for item in items if item.severity == "WARNING")
    if not errors and not warnings:
        return Summary("", "NONE", False)

    parts = []
    if errors:
        parts.append("1 Error" if errors == 1 else f"{errors} Errors")
    if warnings:
        parts.append("1 Warning" if warnings == 1 else f"{warnings} Warnings")
    return Summary(", ".join(parts), "ERROR" if errors else "INFO", bool(errors))

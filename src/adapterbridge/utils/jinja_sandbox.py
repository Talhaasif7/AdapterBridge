"""Render untrusted chat templates in Jinja's sandbox, with a time limit."""

import threading
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment


class TemplateRenderError(ValueError):
    """The template is invalid, raised an error, tried something unsafe, or ran too long."""


def _raise_exception(message: str) -> None:
    raise TemplateRenderError(message)


def render_sandboxed(template: str, timeout_seconds: float = 2.0, **context: Any) -> str:
    """Render `template`, raising TemplateRenderError on any failure.

    A template that runs too long is abandoned in a daemon thread: Python cannot kill it,
    but it cannot block the caller or interpreter exit.
    """
    outcome: dict[str, Any] = {}

    def work() -> None:
        try:
            env = ImmutableSandboxedEnvironment(
                trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
            )
            env.globals["raise_exception"] = _raise_exception
            outcome["text"] = env.from_string(template).render(**context)
        except Exception as e:  # template code can raise anything
            outcome["error"] = f"{type(e).__name__}: {e}"

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(timeout_seconds)
    if thread.is_alive():
        raise TemplateRenderError(f"rendering took longer than {timeout_seconds}s")
    if "error" in outcome:
        raise TemplateRenderError(outcome["error"])
    return outcome["text"]

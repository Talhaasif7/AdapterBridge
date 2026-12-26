"""The `adapterbridge` command line.

Exit codes: 0 success, 1 the adapter has problems, 2 the command could not run.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from adapterbridge.core.inspector import AdapterInspector
from adapterbridge.models.report import IssueSeverity, RemediationAction
from adapterbridge.rules import available_targets
from adapterbridge.version import __version__

app = typer.Typer(
    name="adapterbridge",
    help="Check and repair LoRA adapters for inference engines.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()

TARGET_HELP = "Engine, or engine@version. Available: " + ", ".join(available_targets())
COLOURS = {IssueSeverity.ERROR: "red", IssueSeverity.WARNING: "yellow", IssueSeverity.INFO: "blue"}


@contextmanager
def _errors_exit_2() -> Iterator[None]:
    try:
        yield
    except (OSError, ValueError, KeyError) as e:
        console.print(f"[red]Error:[/] {escape(str(e))}")
        raise typer.Exit(2) from e


def _version_callback(value: bool) -> None:
    if value:
        print(__version__)
        raise typer.Exit


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", callback=_version_callback, is_eager=True, help="Show version."),
) -> None:
    pass


@app.command()
def check(
    path: str = typer.Option(..., "--path", "-p", help="Adapter directory"),
    target: str = typer.Option(..., "--target", "-t", help=TARGET_HELP),
    format: str = typer.Option("text", "--format", "-f", help="text, json, sarif or pr-comment"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write the report to this file"),
    canary: bool = typer.Option(False, "--canary", help="Also check that every layer has a non-zero update"),
    chat_test: bool = typer.Option(False, "--chat-test", help="Also show the adapter's chat template rendered"),
) -> None:
    """Check an adapter against the verified rules for an engine version."""
    if format not in ("text", "json", "sarif", "pr-comment"):
        raise typer.BadParameter(f"unknown format '{format}'", param_hint="--format")
    with _errors_exit_2():
        inspector = AdapterInspector(path, target)
        report = inspector.run_diagnostics()
        canary_result = inspector.run_canary_probe() if canary else None
        chat_result = inspector.run_chat_test() if chat_test else None

    if format == "text":
        table = Table(title=escape(f"{path} -> {report.target_engine}"))
        for column in ("Severity", "Code", "Message"):
            table.add_column(column)
        for issue in report.issues:
            colour = COLOURS[issue.severity]
            label = issue.severity.value.upper() + (" (unverified)" if issue.status == "unverified" else "")
            text = escape(issue.message) + (f"\n[dim]{escape(issue.source)}[/]" if issue.source else "")
            table.add_row(f"[{colour}]{label}[/]", issue.code, text)
        if report.issues:
            console.print(table)
        console.print(f"[{'green' if report.is_compatible else 'red'}]{escape(report.summary)}[/]")
        if canary_result:
            console.print(f"Canary {canary_result.status}: {escape(canary_result.message)}")
        if chat_result:
            console.print(f"Chat template {'ok' if chat_result.success else 'has problems'}:")
            console.print(escape("\n".join(chat_result.issues) or chat_result.rendered_prompt))
    else:
        if format == "json":
            data = report.model_dump(mode="json")
            data["canary"] = canary_result.model_dump() if canary_result else None
            data["chat_test"] = chat_result.model_dump() if chat_result else None
            text = json.dumps(data, indent=2)
        else:
            text = json.dumps(report.to_sarif(), indent=2) if format == "sarif" else report.to_pr_comment()
        if output is None:
            print(text)
        else:
            output.write_text(text, "utf-8")
    if not report.is_compatible or (canary_result and not canary_result.passed):
        raise typer.Exit(1)


@app.command()
def fix(
    src: str = typer.Option(..., "--src", "-s", help="Adapter directory; it is never modified"),
    dst: str = typer.Option(..., "--dst", "-d", help="Where to write the repaired copy"),
    target: str = typer.Option(..., "--target", "-t", help=TARGET_HELP),
    base_model: str | None = typer.Option(None, "--base-model", "-b", help="Base model, if the adapter names none"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace --dst if it exists"),
) -> None:
    """Restore standard PEFT tensor names and a missing base model name, in a new directory."""
    with _errors_exit_2():
        plan = AdapterInspector(src, target).auto_repair(dst, fallback_base_model=base_model, overwrite=overwrite)
        if not plan.operations:
            console.print("Nothing to fix; no files were written.")
            report = AdapterInspector(src, target).run_diagnostics()
        else:
            for op in plan.operations:
                renamed = op.action == RemediationAction.REMAP_TENSOR_KEY
                detail = f"{len(op.details['key_map'])} tensors" if renamed else op.details["base_model"]
                console.print(f"{op.action.value}: {escape(detail)}")
            console.print(f"Wrote {escape(plan.output_path)}")
            report = AdapterInspector(plan.output_path, target).run_diagnostics()
    for issue in report.errors:
        console.print(f"[red]Not fixed:[/] {issue.code}: {escape(issue.message)}")
    if report.errors:
        raise typer.Exit(1)


@app.command()
def verify(
    path: str = typer.Option(..., "--path", "-p", help="Adapter directory"),
    target: str = typer.Option(..., "--target", "-t", help=TARGET_HELP),
    tensor_parallel_size: int = typer.Option(1, "--tensor-parallel-size", "-tp", min=1),
) -> None:
    """Estimate adapter memory and check shapes, from file headers only."""
    with _errors_exit_2():
        result = AdapterInspector(path, target).verify_dry_run(tensor_parallel_size)
    console.print(f"{result.reason} Tensor data: {result.memory_estimate_mb} MiB")
    for issue in result.sharding_issues:
        console.print(f"[red]-[/] {escape(issue)}")
    if not result.success:
        raise typer.Exit(1)


def _request(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload else None
    headers = {"Content-Type": "application/json", "User-Agent": f"adapterbridge/{__version__}"}
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=10) as response:
        return json.load(response)


@app.command()
def doctor(
    endpoint: str = typer.Option(..., "--endpoint", "-e", help="OpenAI-compatible server, e.g. http://localhost:8000"),
    adapter_id: str = typer.Option(..., "--adapter-id", "-a", help="Model name the adapter is served under"),
    prompt: str = typer.Option("Say hello.", "--prompt", "-p", help="Prompt for one test completion"),
) -> None:
    """Ask a running server whether it lists the adapter and can answer one prompt with it."""
    if not endpoint.startswith(("http://", "https://")):
        raise typer.BadParameter("must start with http:// or https://", param_hint="--endpoint")
    base = endpoint.rstrip("/").removesuffix("/v1") + "/v1"
    with _errors_exit_2():
        models = [m.get("id") for m in _request(f"{base}/models").get("data", [])]
        if adapter_id not in models:
            console.print(f"[red]{escape(adapter_id)} is not served.[/] The server lists: {escape(str(models))}")
            raise typer.Exit(1)
        messages = [{"role": "user", "content": prompt}]
        reply = _request(f"{base}/chat/completions", {"model": adapter_id, "messages": messages, "max_tokens": 10})
    console.print(f"[green]{escape(adapter_id)} is served and answered:[/] {escape(json.dumps(reply.get('choices')))}")


if __name__ == "__main__":
    app()

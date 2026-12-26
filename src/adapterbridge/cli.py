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

from adapterbridge.core.compiler import CERTIFICATE, CompileError, compile_chain
from adapterbridge.core.inspector import AdapterInspector
from adapterbridge.core.spectrum import Spectrum
from adapterbridge.core.spectrum import analyze as analyze_update
from adapterbridge.models.report import IssueSeverity, RemediationAction
from adapterbridge.rules import available_targets
from adapterbridge.version import __version__

app = typer.Typer(
    name="adapterbridge",
    help="Check, analyse and compile LoRA adapters and LoRA chains.",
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
            table.add_column(column, overflow="fold")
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
                if op.action == RemediationAction.REMAP_TENSOR_KEY:
                    console.print(f"Restored the names of {len(op.details['key_map'])} tensors.")
                elif op.action == RemediationAction.SET_BASE_MODEL:
                    console.print(f"Set the base model to {escape(op.details['base_model'])}.")
                else:
                    console.print(f"Added a Modelfile for {escape(op.details['base_model'])}.")
            console.print(f"Wrote {escape(plan.output_path)}.")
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


@app.command()
def analyze(
    path: str = typer.Option(..., "--path", "-p", help="Adapter directory or chain directory"),
    format: str = typer.Option("text", "--format", "-f", help="text or json (json includes all singular values)"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write the JSON to this file"),
) -> None:
    """Report the size, spectrum and rank of every layer's update, without forming dense matrices."""
    if format not in ("text", "json"):
        raise typer.BadParameter(f"unknown format '{format}'", param_hint="--format")
    with _errors_exit_2():
        result = analyze_update(path)
        if output is not None:
            output.write_text(result.model_dump_json(indent=2), "utf-8")
    if format == "json":
        if output is None:
            print(result.model_dump_json(indent=2))
        return
    longest = max(len(layer.singular_values) for layer in result.layers)
    ranks = [2**i for i in range(longest.bit_length()) if 2**i < longest][-6:]
    table = Table(title=escape(path), caption="k=...: share of the squared Frobenius norm kept at rank k")
    for column in (
        "Layer",
        "Shape",
        "Fro. norm",
        "Spectral",
        "Stable rank",
        "Eff. rank",
        *(f"k={k}" for k in ranks),
    ):
        table.add_column(column, overflow="fold")

    def row(s: Spectrum) -> list[str]:
        shape = f"{s.shape[0]}x{s.shape[1]}" if s.shape else ""
        cells = [escape(s.name), shape, f"{s.frobenius_norm:.4g}", f"{s.spectral_norm:.4g}"]
        if s.energy is None or s.stable_rank is None or s.effective_rank is None:
            return [*cells, *["zero update"] * (2 + len(ranks))]
        kept = [f"{s.energy[min(k, len(s.energy)) - 1]:.4f}" for k in ranks]
        return [*cells, f"{s.stable_rank:.2f}", f"{s.effective_rank:.2f}", *kept]

    for layer in result.layers:
        table.add_row(*row(layer))
    table.add_section()
    table.add_row(*row(result.overall))
    console.print(table)


@app.command("compile")
def compile_command(
    chain: str = typer.Option(..., "--chain", "-c", help="Chain directory written by adapterbridge.chain"),
    dst: str = typer.Option(..., "--dst", "-d", help="Where to write the adapter"),
    target: str = typer.Option(..., "--target", "-t", help=TARGET_HELP),
    rank: int | None = typer.Option(None, "--rank", "-r", min=1, help="Compile to this rank"),
    tol: float | None = typer.Option(None, "--tol", min=0, help="Largest relative weight error per layer [0.01]"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace --dst if it exists"),
) -> None:
    """Turn a training chain into one PEFT adapter, with a certificate of the exact weight error."""
    if rank is not None and tol is not None:
        raise typer.BadParameter("give --rank or --tol, not both")
    try:
        with _errors_exit_2():
            result = compile_chain(chain, dst, target, rank, 0.01 if tol is None else tol, overwrite)
    except CompileError as e:
        console.print(f"[red]Not compiled:[/] {escape(str(e))}")
        raise typer.Exit(1) from e
    console.print(f"Compiled {result.chain_blocks} block(s) into one rank-{result.rank} adapter: {escape(dst)}")
    console.print(f"Largest relative weight error of any layer: {result.worst_relative_frobenius_error:.3g}")
    if result.server_flag:
        console.print(f"Serve {result.target} with {result.server_flag} or higher.")
    for warning in result.engine_warnings:
        console.print(f"[yellow]Note:[/] {escape(warning)}")
    console.print(f"{CERTIFICATE} certifies weight error, not task accuracy.")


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

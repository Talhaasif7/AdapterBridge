"""The generated pages are up to date, links point to files that exist, and the README quickstart runs."""

import importlib.util
import re
import shlex
import shutil
import sys
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from adapterbridge import cli
from adapterbridge.core.lineage import scan_checkpoint
from adapterbridge.core.remapper import rename_tensors

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    ROOT / "README.md",
    ROOT / "CHANGELOG.md",
    ROOT / "experiments/README.md",
    *sorted((ROOT / "docs").glob("*.md")),
]


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_rules_page_matches_the_rule_files():
    script = load_script(ROOT / "scripts/write_rules_doc.py")
    assert script.PAGE.read_text("utf-8") == script.render(), "run scripts/write_rules_doc.py"


def test_the_result_tables_match_the_raw_results():
    script = load_script(ROOT / "experiments/make_tables.py")
    page = script.PAGE.read_text("utf-8")
    assert page == script.render(page), "run experiments/make_tables.py"
    front = script.FRONT.read_text("utf-8")
    assert front == script.render_front(front), "run experiments/make_tables.py"


def test_the_measured_rate_ignores_rounding_noise(monkeypatch):
    np, _ = pytest.importorskip("numpy"), pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    measured_rate = load_script(ROOT / "experiments/quadratic.py").measured_rate
    losses = 80 * 0.5 ** np.arange(301.0)
    for floor in (0.0, 1e-30):  # what rounding leaves once the loss is too small for double precision
        noisy = np.where(losses > 1e-30, losses, floor)
        assert measured_rate(noisy) == (pytest.approx(0.5, rel=1e-9), 66)
    assert measured_rate(80 * 0.95 ** np.arange(301.0)) == (pytest.approx(0.95, rel=1e-9), 300)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_relative_links_exist(page):
    for target in re.findall(r"\]\(([^)#\s]+)", page.read_text("utf-8")):
        assert target.startswith("https://") or (page.parent / target).exists(), target


def test_the_readme_links_also_work_on_pypi():
    """PyPI shows the README without the repository around it, so every link must be a full address."""
    targets = re.findall(r"\]\(([^)#\s]+)", (ROOT / "README.md").read_text("utf-8"))
    assert [t for t in targets if not t.startswith("https://")] == []
    repository = r"https://(?:github\.com/Talhaasif7/adapterbridge/blob|raw\.githubusercontent\.com/Talhaasif7/adapterbridge)/main/(.+)"
    files = [match[1] for t in targets if (match := re.fullmatch(repository, t))]
    assert len(files) > 5 and [f for f in files if not (ROOT / f).is_file()] == []


def test_the_readme_quickstart_runs(tmp_path, monkeypatch):
    """Runs the README's code as written, except that the model is a tiny random one on disk."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    page = (ROOT / "README.md").read_text("utf-8").split("### With a real model")[1]
    python, shell = re.findall(r"```(?:python|bash)\n(.*?)```", page, re.S)[:2]
    monkeypatch.chdir(tmp_path)
    config = transformers.Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    )  # fmt: skip
    transformers.Qwen2ForCausalLM(config).save_pretrained("tiny")
    assert python.count('"Qwen/Qwen2.5-0.5B"') == 1
    ids = torch.randint(0, 32, (2, 8))
    batches = [dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)] * 120
    exec(python.replace("Qwen/Qwen2.5-0.5B", "tiny"), {"batches": batches})

    commands = [line for line in shell.replace("\\\n", " ").splitlines() if line.startswith("adapterbridge ")]
    assert [c.split()[1] for c in commands] == ["compile", "check"]
    for command in commands:
        result = CliRunner().invoke(cli.app, command.split("#")[0].split()[1:])
        assert result.exit_code == 0, result.output


def words(text):
    """What a reader sees, without table borders (they differ between systems) and decimals (their last digits do)."""
    return re.sub(r"\d+\.\d+(e[-+]\d+)?", "#", re.sub("[\u2500-\u257f]", " ", text)).split()


@pytest.mark.parametrize("page", ["README.md", "docs/guide.md"])
def test_the_commands_print_what_the_page_shows(page, tmp_path, monkeypatch, capsys):
    """Runs every console block of the page in order, in one folder, as a reader would."""
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "console", Console(width=100, legacy_windows=False))
    for name in ("my-adapter", "old-adapter"):
        shutil.copytree(ROOT / "examples/sample_adapter", name)
    names = scan_checkpoint("my-adapter").tensor_manifest
    rename_tensors(
        Path("old-adapter/adapter_model.safetensors"), {k: k.removeprefix("base_model.model.") for k in names}
    )

    text = (ROOT / page).read_text("utf-8")
    chain_script = re.search(
        r"```python\n(import torch\nfrom torch import nn.*?)```", (ROOT / "README.md").read_text("utf-8"), re.S
    )[1]
    scripts = {"train_chain.py": chain_script}
    if lora := re.search(r"```python\n(config = .*?\n)```", text):
        scripts["train_lora.py"] = re.sub(r"config = .*\n", lora[1], chain_script).replace(
            'save("chain")', 'save("lora")'
        )

    blocks = re.findall(r"```console\n\$ (.*?)\n(.*?)```", text, re.S)
    assert len(blocks) >= 6
    for command, shown in blocks:
        program, *arguments = shlex.split(command)
        if program == "python":
            exec(scripts[arguments[0]], {})
            printed = capsys.readouterr().out
        else:
            printed = CliRunner().invoke(cli.app, arguments).output
        assert words(printed) == words(shown), command


def test_links_to_headings_exist():
    """Links such as #train-compile-serve, by GitHub's rule for heading names."""
    for page, pattern in (("docs/guide.md", r"\]\(#(.*?)\)"), ("README.md", r"adapterbridge#(.*?)\)")):
        text = (ROOT / page).read_text("utf-8")
        headings = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.*)$", text, re.M)}
        links = set(re.findall(pattern, text))
        assert links and links <= headings


def test_the_examples_run(capsys):
    for path in sorted((ROOT / "examples").glob("*.py")):
        load_script(path)
        assert capsys.readouterr().out
        sys.modules.pop(path.stem, None)

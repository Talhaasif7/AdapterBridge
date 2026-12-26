"""The generated pages are up to date, links point to files that exist, and the README quickstart runs."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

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
    from typer.testing import CliRunner

    from adapterbridge.cli import app

    python, shell = re.findall(r"```(?:python|bash)\n(.*?)```", (ROOT / "README.md").read_text("utf-8"), re.S)[1:3]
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
        result = CliRunner().invoke(app, command.split("#")[0].split()[1:])
        assert result.exit_code == 0, result.output


def test_the_examples_run(capsys):
    for path in sorted((ROOT / "examples").glob("*.py")):
        load_script(path)
        assert capsys.readouterr().out
        sys.modules.pop(path.stem, None)

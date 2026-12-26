"""Write docs/target_engines.md from the rule files. A test checks that the page is up to date."""

from pathlib import Path

from adapterbridge.rules import available_targets, load_rules

PAGE = Path(__file__).resolve().parents[1] / "docs" / "target_engines.md"
INTRO = """# Engine rules

<!-- Written by scripts/write_rules_doc.py. Do not edit by hand. -->

Each rule file describes one engine version. Every rule links to the line of engine source it was read from, at that
version's tag. `verified` means the behaviour was read in that source. It does not mean that the engine was run.
Unverified rules are only ever warnings.

A version without a rule file is refused: behaviour changes between versions, and guessing is what this tool should prevent.
To add a version, copy a file in `src/adapterbridge/rules/`, check every rule against the new tag, and run this script.
"""


def render() -> str:
    parts = [INTRO]
    for target in available_targets():
        rules = load_rules(target)
        parts.append(f"\n## {target}\n")
        if not rules.supports_adapters:
            parts.append("Does not load LoRA adapters.\n")
        elif rules.max_rank:
            parts.append(
                f"[Rank]({rules.url(rules.rank_source or '')}): `{rules.rank_flag}` can be {rules.rank_choices}; the default "
                f"is {rules.rank_default}. `compile` uses these values.\n"
            )
        elif rules.rank_flag:
            default = (
                f"the default is {rules.rank_default}" if rules.rank_default else "taken from the adapters by default"
            )
            parts.append(
                f"[Rank]({rules.url(rules.rank_source or '')}): set by `{rules.rank_flag}`, {default}. No upper limit found.\n"
            )
        else:
            parts.append("Rank: no limit found.\n")
        parts.append("| Code | Level | What happens | Source |\n|---|---|---|---|")
        for rule in rules.rules:
            level = rule.severity + ("" if rule.status == "verified" else " (unverified)")
            parts.append(f"| `{rule.code}` | {level} | {rule.message} | [source]({rules.url(rule.source)}) |")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    PAGE.write_text(render(), "utf-8", newline="\n")
    print("wrote", PAGE)

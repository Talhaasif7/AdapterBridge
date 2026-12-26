"""Turn a target string such as 'vllm' or 'vllm@0.6.4' into an engine profile."""

from importlib.metadata import entry_points

from adapterbridge.models.target_spec import BaseTargetProfile
from adapterbridge.rules import available_targets, load_rules
from adapterbridge.targets.profile import RuleProfile


def get_target_profile(target: str) -> BaseTargetProfile:
    """Use a shipped rule file if the engine has one, otherwise a third-party plugin.

    Raises UnknownRulesError if there are no rules for the engine or version.
    """
    engine = str(target).strip().lower().partition("@")[0]
    if not any(known.startswith(f"{engine}@") for known in available_targets()):
        for ep in entry_points(group="adapterbridge.targets"):
            if ep.name == engine:
                return ep.load()()
    return RuleProfile(load_rules(target))

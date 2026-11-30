"""Guardrail link checks shared by conversion and runtime, without SDK imports."""


def validate_guardrail_transfers(config, aliases, targets):
    originals = {value: key for key, value in aliases.items()}
    for agent, local in config["agents"].items():
        for name in dict.fromkeys([*config["application"], *local]):
            rule = config["definitions"][name]
            action = rule.get("action", {})
            if not rule.get("enabled", False) or "transferAgent" not in action:
                continue
            target = action["transferAgent"]["agent"]
            if target not in aliases:
                raise ValueError(f"{name}: unknown transfer agent {target!r}")
            if aliases[target] not in targets.get(agent, set()):
                raise ValueError(
                    f"{name}: unsupported guardrail transfer from {originals.get(agent, agent)!r} "
                    f"to {target!r}. Attach the guardrail only to agents that can reach its "
                    "target directly, or adjust the agent hierarchy. "
                    "Cross-tree guardrail routing is not supported.")

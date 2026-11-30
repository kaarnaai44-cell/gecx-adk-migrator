"""Directional handoff conditions. Native ADK performs the actual transfer."""
from celpy import Environment, json_to_cel
from .callbacks import run_callback


class Handoffs:
    def __init__(self, rules, root, aliases=None):
        self.rules = {}
        for rule in rules:
            parent, child = rule["parent"], rule["childAgent"]
            direction = rule.get("direction")
            if direction == "PARENT_TO_CHILD":
                owner, target = parent, child
            elif direction == "CHILD_TO_PARENT":
                owner, target = child, parent
            else:
                raise ValueError(f"Unknown transfer direction {direction!r}")
            key = f"{owner}->{target}"
            branches = [kind for kind in ("deterministicTransfer", "disablePlannerTransfer") if kind in rule]
            if len(branches) != 1:
                raise ValueError(f"{key}: expected one transfer rule type")
            branch = branches[0]
            condition = rule[branch]
            if "expressionCondition" in condition:
                expr = condition["expressionCondition"]["expression"]
                env = Environment()
                program = env.program(env.compile(expr))
                async def matches(ctx, program=program):
                    state = ctx.state.to_dict()
                    values = {k: json_to_cel(v) for k, v in state.items() if k.isidentifier()}
                    values.setdefault("state", json_to_cel(state))
                    return bool(program.evaluate(values))
            else:
                record = condition.get("pythonCodeCondition")
                if not record:
                    raise ValueError(f"{key}: unknown handoff condition")
                async def matches(ctx, record=record):
                    result = await run_callback(root, record, ctx, aliases=aliases)
                    if not isinstance(result, bool):
                        raise ValueError("Python handoff condition must return a boolean")
                    return result
            self.rules.setdefault(owner, []).append((target, branch, matches))

    async def first(self, owner, ctx):
        for target, kind, condition in self.rules.get(owner, []):
            if await condition(ctx):
                return target, kind
        return None, None

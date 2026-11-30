"""Small runtime used by migrated text ADK apps. All turn data is invocation-local."""
import copy
import json
from google.adk.models import LlmResponse
from google.genai import types

from .callbacks import run_callback
from .guardrails import GUARD_TRANSFER_PREFIX, GeminiBackend, Guards, transfer, verdict
from .handoffs import Handoffs
from .instructions import append_snapshot, compile_prompt, render, text_of, tracked_state
from .topology import validate_guardrail_transfers


class Runtime:
    def __init__(self, root, detectors=None, backend=None):
        self.root = root
        self.cfg = json.loads((root / "bindings.json").read_text(encoding="utf-8"))
        cfg = json.loads((root / "guardrails.json").read_text(encoding="utf-8"))
        self.guard = Guards(cfg, self.cfg["aliases"], detectors or {}, backend or GeminiBackend())
        self.handoffs = Handoffs(self.cfg["transfers"], root, self.cfg["aliases"])

    def validate_transfers(self, root_agent):
        """Recheck edited guardrail bindings against the constructed ADK tree."""
        targets = {}
        def visit(agent):
            available = {child.name for child in agent.sub_agents
                         if getattr(child, "mode", None) not in ("task", "single_turn")}
            parent = agent.parent_agent
            if parent is not None:
                if not agent.disallow_transfer_to_parent:
                    available.add(parent.name)
                if not agent.disallow_transfer_to_peers:
                    available.update(peer.name for peer in parent.sub_agents
                                     if peer is not agent and getattr(peer, "mode", None)
                                     not in ("task", "single_turn"))
            # ADK permits self-transfers only when a transfer tool is available.
            if available:
                available.add(agent.name)
            targets[agent.name] = available
            for child in agent.sub_agents:
                visit(child)
        visit(root_agent)
        validate_guardrail_transfers(self.guard.cfg, self.cfg["aliases"], targets)

    def bind(self, agent, *, model):
        spec = self.cfg["agents"][agent]
        global_text = (self.root / "instructions/global.txt").read_text(encoding="utf-8")
        local_text = (self.root / "instructions" / f"{agent}.txt").read_text(encoding="utf-8")
        template = compile_prompt("\n\n".join(t for t in [global_text, local_text] if t))
        rules = self.guard.active[agent]
        key = f"temp:gecx:{agent}:"

        def instruction(ctx):
            return render(template, dict(ctx.state))

        async def callbacks(hook, ctx, **extra):
            for record in spec["callbacks"].get(hook, []):
                value = await run_callback(self.root, record, ctx, aliases=self.cfg["aliases"], **extra)
                if value is not None:
                    return value
            return None

        async def code_guards(hook, ctx, **extra):
            for name, kind, rule in rules:
                if kind == "codeCallback":
                    record = next((r for r in rule[kind].values() if r["function"] == hook), None)
                    if record and not record.get("disabled"):
                        decision = await run_callback(self.root, record, ctx, aliases=self.cfg["aliases"], **extra)
                        if verdict(decision):
                            return await self.guard.action(name, rule, ctx, model, text_of(ctx.user_content))
            return None

        async def check(side, ctx, text, response=None):
            effective = ctx.state.get(key + "instruction")
            if effective is None:
                effective = render(template, ctx.state.to_dict())
            for name, kind, rule in rules:
                input_marker = "temp:gecx:guard-transfer:" + name
                if side == "input" and ctx.state.get(input_marker) == ctx.invocation_id:
                    continue
                if await self.guard.evaluate(name, kind, rule, side, text, ctx, effective, model, response):
                    if side == "input" and "transferAgent" in rule["action"]:
                        ctx.state[input_marker] = ctx.invocation_id
                    return await self.guard.action(name, rule, ctx, model, text)
            return None

        async def check_input(ctx):
            if ctx.state.get(key + "input_id") == ctx.invocation_id:
                return None
            ctx.state[key + "input_id"] = ctx.invocation_id
            return await check("input", ctx, text_of(ctx.user_content))

        async def check_output(ctx, response):
            text = text_of(response.content)
            reason = getattr(response.finish_reason, "value", response.finish_reason)
            if not text and not response.error_code and reason != "SAFETY":
                return None
            return await check("output", ctx, text, response)

        def agent_result(response):
            if any(part.function_call for part in (response.content.parts or [])):
                raise ValueError("A guardrail transfer requires a model lifecycle hook")
            return response.content

        async def before_agent(callback_context):
            ctx = callback_context
            if ctx.run_config and ctx.run_config.streaming_mode.name != "NONE":
                raise ValueError("Migrated runtime supports complete text turns. Use StreamingMode.NONE.")
            ctx.state.setdefault("_session", {"modality": "TEXT", "channel": "API"})
            for field, value in self.cfg["defaults"].items():
                if field not in ctx.state:
                    ctx.state[field] = copy.deepcopy(value)
            blocked = await code_guards("before_agent_callback", ctx)
            if blocked:
                return agent_result(blocked)
            candidate = await callbacks("before_agent_callback", ctx)
            if candidate is not None:
                blocked = await check_input(ctx) or await check_output(ctx, LlmResponse(content=candidate))
                return agent_result(blocked) if blocked else candidate
            return None

        async def before_model(callback_context, llm_request):
            ctx, req = callback_context, llm_request
            candidate = await callbacks("before_model_callback", ctx, llm_request=req)
            effective = text_of(req.config.system_instruction)
            ctx.state[key + "instruction"] = effective
            append_snapshot(req, tracked_state(effective, ctx))
            blocked = await check_input(ctx) or await code_guards("before_model_callback", ctx, llm_request=req)
            if blocked:
                return blocked
            safety = {}
            for name, kind, rule in rules:
                if kind == "modelSafety" and name not in self.guard.detectors:
                    for item in rule[kind].get("safetySettings", []):
                        cat = item["category"]
                        if cat in safety and safety[cat] != item:
                            raise ValueError(f"Conflicting model safety thresholds for {agent}: {cat}")
                        safety[cat] = item
            if safety:
                existing = {s.category.value: s for s in req.config.safety_settings or []}
                existing.update({k: types.SafetySetting(**v) for k, v in safety.items()})
                req.config.safety_settings = list(existing.values())
            if candidate is not None:
                return await check_output(ctx, candidate) or candidate
            target, kind = await self.handoffs.first(agent, ctx)
            if kind == "deterministicTransfer":
                marker = key + "forced:" + target
                if ctx.state.get(marker) != ctx.invocation_id:
                    ctx.state[marker] = ctx.invocation_id
                    return transfer(target)
            return None

        async def after_model(callback_context, llm_response):
            ctx = callback_context
            modified = await callbacks("after_model_callback", ctx, llm_response=llm_response)
            response = modified if modified is not None else llm_response
            blocked = await code_guards("after_model_callback", ctx, llm_response=response)
            return blocked or await check_output(ctx, response) or modified

        async def after_agent(callback_context):
            ctx = callback_context
            blocked = await code_guards("after_agent_callback", ctx)
            if blocked:
                return agent_result(blocked)
            candidate = await callbacks("after_agent_callback", ctx)
            if candidate is not None:
                blocked = await check_output(ctx, LlmResponse(content=candidate))
                return agent_result(blocked) if blocked else candidate
            return None

        def is_guard_transfer(tool, args, ctx):
            if tool.name != "transfer_to_agent":
                return False
            record = ctx.state.get(GUARD_TRANSFER_PREFIX + (ctx.function_call_id or ""))
            if not record:
                return False
            expected = {"invocation": ctx.invocation_id, "agent": agent,
                        "target": args.get("agent_name")}
            if record != expected:
                raise ValueError("Guardrail transfer identity or destination changed")
            return True

        async def before_tool(tool, args, tool_context):
            # A guardrail outcome is authoritative, not a planner suggestion.
            # Match the specific runtime-issued call, never just its target.
            if is_guard_transfer(tool, args, tool_context):
                return None
            if tool.name == "transfer_to_agent":
                target, kind = await self.handoffs.first(agent, tool_context)
                if kind == "disablePlannerTransfer" and target == args.get("agent_name"):
                    return {"transferred": False, "reason": "Transfer disabled by the active handoff rule."}
            return await callbacks("before_tool_callback", tool_context, tool=tool, args=args)

        async def after_tool(tool, args, tool_context, tool_response):
            if is_guard_transfer(tool, args, tool_context):
                if tool_context.actions.transfer_to_agent != args["agent_name"]:
                    raise ValueError("Guardrail transfer did not execute")
                tool_context.state[GUARD_TRANSFER_PREFIX + tool_context.function_call_id] = None
                return None
            return await callbacks("after_tool_callback", tool_context, tool=tool, args=args, tool_response=tool_response)

        settings = spec.get("model_settings", {})
        generation = {}
        if settings.get("temperature") is not None:
            generation["temperature"] = settings["temperature"]
        if settings.get("thinkingLevel") not in (None, "DEFAULT", "THINKING_LEVEL_UNSPECIFIED"):
            generation["thinking_config"] = types.ThinkingConfig(thinking_level=settings["thinkingLevel"])
        return dict(model=model, generate_content_config=types.GenerateContentConfig(**generation), instruction=instruction, before_agent_callback=before_agent, after_agent_callback=after_agent,
                    before_model_callback=before_model, after_model_callback=after_model,
                    before_tool_callback=before_tool, after_tool_callback=after_tool)

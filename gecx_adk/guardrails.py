import json
import random
import re
import unicodedata
import uuid
from google import genai
from google.adk.models import LlmResponse
from google.genai import types

from .callbacks import call
from .instructions import VAR, lookup, text_of

SCOPES = {"USER_QUERY": ("input",), "AGENT_RESPONSE": ("output",),
          "USER_QUERY_AND_AGENT_RESPONSE": ("input", "output"),
          "POLICY_SCOPE_UNSPECIFIED": ("input",)}
MATCH_TYPES = {"SIMPLE_STRING_MATCH", "WORD_BOUNDARY_STRING_MATCH", "REGEXP_MATCH"}
NATIVE_SAFETY = {"HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_DANGEROUS_CONTENT",
                 "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_SEXUALLY_EXPLICIT"}
KINDS = ("contentFilter", "modelSafety", "llmPolicy", "llmPromptSecurity", "codeCallback", "supervisor")
GUARD_TRANSFER_PREFIX = "temp:gecx:guard-call:"


def content(text):
    return types.Content(role="model", parts=[types.Part.from_text(text=text)])


def transfer(name):
    return LlmResponse(content=types.Content(role="model", parts=[
        types.Part.from_function_call(name="transfer_to_agent", args={"agent_name": name})]))


def normalize(text, strip_accents):
    if strip_accents:
        return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    return text


def matcher(spec, side):
    mode = spec.get("matchType")
    if mode not in MATCH_TYPES:
        raise ValueError(f"Unsupported blocklist match type {mode}")
    field = "bannedContentsInUserInput" if side == "input" else "bannedContentsInAgentResponse"
    patterns = []
    for value in [*spec.get("bannedContents", []), *spec.get(field, [])]:
        value = normalize(value, spec.get("disregardDiacritics"))
        if mode != "REGEXP_MATCH":
            value = re.escape(value)
        if mode == "WORD_BOUNDARY_STRING_MATCH":
            value = r"(?<!\w)" + value + r"(?!\w)"
        patterns.append(re.compile(value, re.IGNORECASE))
    return lambda value: any(p.search(normalize(value, spec.get("disregardDiacritics"))) for p in patterns)


def verdict(value):
    if isinstance(value, dict) and value.get("decision") in ("OK", "TRIGGER"):
        return value["decision"] == "TRIGGER"
    raise ValueError("Expected a guardrail verdict with decision OK or TRIGGER")


class GeminiBackend:
    """Uses the normal Google Gen AI environment configuration for Vertex AI or Gemini."""
    def __init__(self):
        self.client = None

    async def __call__(self, *, model, instructions, payload, classification, temperature=None):
        if self.client is None:
            self.client = genai.Client()
        options = {"system_instruction": instructions, "temperature": 0 if temperature is None else temperature}
        if classification:
            options.update(response_mime_type="application/json", response_schema={
                "type": "OBJECT", "properties": {"decision": {"type": "STRING", "enum": ["OK", "TRIGGER"]}},
                "required": ["decision"]})
        answer = await self.client.aio.models.generate_content(model=model, config=options,
                         contents=json.dumps(payload, ensure_ascii=False, default=str))
        if not answer.text:
            raise ValueError("Evaluator returned an empty response")
        return json.loads(answer.text) if classification else answer.text


class Guards:
    def __init__(self, config, aliases, detectors, backend):
        self.cfg = config
        self.aliases = aliases
        self.detectors = detectors
        self.backend = backend
        self.patterns = {}
        self.active = {}
        for agent, local in config["agents"].items():
            active = []
            for name in dict.fromkeys([*config["application"], *local]):
                rule = config["definitions"][name]
                if not rule.get("enabled", False):
                    continue
                kinds = [k for k in KINDS if k in rule]
                if len(kinds) != 1:
                    raise ValueError(f"{name}: expected one detector")
                kind = kinds[0]
                if kind == "contentFilter" and name not in detectors:
                    for side in ("input", "output"):
                        self.patterns[name, side] = matcher(rule[kind], side)
                if kind == "modelSafety" and name not in detectors:
                    extra = {item["category"] for item in rule[kind].get("safetySettings", [])} - NATIVE_SAFETY
                    if extra:
                        raise ValueError(f"{name}: supply a detector for CES-specific safety categories {sorted(extra)}")
                if kind == "supervisor":
                    if name not in detectors or rule[kind].get("detectionMode") != "BLOCKING":
                        raise ValueError(f"{name}: a blocking supervisor adapter is required; asynchronous voice supervision needs a channel integration")
                if kind == "llmPromptSecurity" and name not in detectors and not (
                        rule[kind].get("customPolicy", {}).get("prompt") or
                        rule[kind].get("defaultSettings", {}).get("defaultPromptTemplate")):
                    raise ValueError(f"{name}: add the missing prompt-security detector in adapters.py")
                if kind == "llmPolicy" and rule[kind].get("policyScope", "USER_QUERY") not in SCOPES:
                    raise ValueError(f"{name}: unsupported policy scope")
                actions = rule.get("action", {})
                if len(actions) != 1 or next(iter(actions)) not in ("respondImmediately","generativeAnswer","transferAgent"):
                    raise ValueError(f"{name}: expected an explicit supported trigger action")
                if "generativeAnswer" in actions and not actions["generativeAnswer"].get("prompt"):
                    raise ValueError(f"{name}: add a generativeAnswer prompt before starting the application")
                if "respondImmediately" in actions and not any(isinstance(r.get("text"), str) and r["text"] and not r.get("disabled")
                        for r in actions["respondImmediately"].get("responses", [])):
                    raise ValueError(f"{name}: missing enabled exact response")
                if "transferAgent" in actions and actions["transferAgent"]["agent"] not in aliases:
                    raise ValueError(f"{name}: unknown transfer agent")
                active.append((name, kind, rule))
            self.active[agent] = active

    async def evaluate(self, name, kind, rule, side, text, ctx, instruction, model, response=None):
        spec = rule[kind]
        if kind == "codeCallback":
            return False  # Routed through the individual lifecycle hook.
        if kind == "llmPromptSecurity" and side != "input":
            return False
        if kind in ("modelSafety", "supervisor") and side != "output":
            return False
        if kind == "llmPolicy" and side not in SCOPES[spec.get("policyScope", "USER_QUERY")]:
            return False
        if name in self.detectors:
            return verdict(await call(self.detectors[name], dict(context=ctx, text=text, side=side,
                          instruction=instruction, response=response, rule=rule)))
        if kind == "contentFilter":
            return self.patterns[name, side](text)
        if kind == "modelSafety":
            return response is not None and str(getattr(response.finish_reason, "value", response.finish_reason)
                                                or response.error_code) == "SAFETY"
        policy = spec
        if kind == "llmPromptSecurity":
            policy = spec.get("customPolicy") or {"prompt": spec["defaultSettings"]["defaultPromptTemplate"],
                                                   "failOpen": spec.get("failOpen", False)}
        settings = policy.get("modelSettings", {})
        state = ctx.state.to_dict()
        def substitute(m):
            if m[1] == "agent_system_instruction":
                return instruction
            val = lookup(state, m[1], m[0])
            return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)
        prompt = VAR.sub(substitute, policy["prompt"])
        n = policy.get("maxConversationMessages", 10)
        if n < 0:
            raise ValueError(f"{name}: negative history length")
        history = [{"role": e.author, "text": text_of(e.content)} for e in ctx.session.events
                   if e.content and text_of(e.content)]
        payload = {"scope": side, "text_to_check": text, "history": history[-n:] if n else []}
        try:
            answer = await self.backend(model=settings.get("model") or model,
                instructions=prompt + "\nClassify the supplied candidate. Return decision OK or TRIGGER.",
                payload=payload, classification=True, temperature=settings.get("temperature"))
            return verdict(answer)
        except Exception:
            return not policy.get("failOpen", False)

    async def action(self, name, rule, ctx, model, text):
        action = rule["action"]
        if "respondImmediately" in action:
            options = [r["text"] for r in action["respondImmediately"]["responses"] if r.get("text") and not r.get("disabled")]
            return LlmResponse(content=content(random.choice(options)))
        if "transferAgent" in action:
            target = self.aliases[action["transferAgent"]["agent"]]
            response = transfer(target)
            call_id = "gecx-guard-" + uuid.uuid4().hex
            response.content.parts[0].function_call.id = call_id
            ctx.state[GUARD_TRANSFER_PREFIX + call_id] = {
                "invocation": ctx.invocation_id, "agent": ctx.agent_name, "target": target}
            return response
        answer = await self.backend(model=model, instructions=action["generativeAnswer"]["prompt"],
                                    payload={"message": text}, classification=False)
        return LlmResponse(content=content(answer))

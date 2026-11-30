"""Render trusted instruction templates and keep tracked state outside system instructions."""
import json
import re
from jinja2 import ChainableUndefined, Undefined
from jinja2.sandbox import SandboxedEnvironment
from google.genai import types

VAR = re.compile(r"(?<!\{)\{([A-Za-z_]\w*(?:\.\w+)*)\}(?!\})")
STATIC = re.compile(r"\{\{\s*([A-Za-z_]\w*(?:\.\w+)*)\s*\}\}")
TAG = re.compile(r"\{@(start|end)(Modality|Channel)_?(\w+)\}")
CHANNELS = {"googleccaasvoice": "CONTACT_CENTER_AS_A_SERVICE", "googleccaaschat": "CONTACT_CENTER_AS_A_SERVICE_CHAT",
            "googletelephonyplatform": "GOOGLE_TELEPHONY_PLATFORM",
            "audiocodes": "CONTACT_CENTER_INTEGRATION", "whatsapp": "WHATSAPP"}
ENV = SandboxedEnvironment(undefined=ChainableUndefined, keep_trailing_newline=True, autoescape=False)
def static_value(value, name):
    if value is None or isinstance(value, Undefined):
        return "{{" + name + "}}"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


ENV.filters["ces_static"] = static_value
ENV.globals.update(length=len, null=None)


def lookup(state, key, fallback=None):
    value = state
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return fallback
        value = value[part]
    return value


def compile_prompt(text):
    def tag(m):
        if m[1] == "end":
            return "{% endif %}"
        kind, value = m[2].lower(), m[3]
        expected = CHANNELS.get(value.lower(), value.upper())
        return "{% if _session." + kind + " == " + repr(expected) + " %}"
    text = TAG.sub(tag, text)
    text = re.sub(r"\{%\s*else if\b", "{% elif", text)
    # Preserve unresolved simple static substitutions, as CES does.
    text = STATIC.sub(lambda m: "{{ " + m[1] + " | ces_static(" + repr(m[1]) + ") }}", text)
    # Preserve literal DTMF pound strings used in telephony instructions.
    text = re.sub(r"\{#\d*#?\}", lambda m: "{{ " + repr(m[0]) + " }}", text)
    return ENV.from_string(text)


def render(template, state):
    return template.render(state)


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "\n".join(text_of(item) for item in content)
    parts = getattr(content, "parts", None)
    if parts is None:
        return getattr(content, "text", "") or ""
    return "".join(p.text for p in parts if p.text and not getattr(p, "thought", False))


def tracked_state(instruction, context):
    state = context.state.to_dict()
    return {key: lookup(state, key) for key in sorted(set(VAR.findall(instruction)))
            if key.split(".")[0] in state}


def append_snapshot(request, values):
    if values:
        body = json.dumps(values, ensure_ascii=False, default=str)
        request.contents.append(types.Content(role="user", parts=[
            types.Part.from_text(text=f"<state_update>{body}</state_update>")]))

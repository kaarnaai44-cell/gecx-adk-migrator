"""One-time code generation from a CX Agent Studio export."""
import argparse
import hashlib
import json
import keyword
import os
import re
import tempfile
import zipfile
from pathlib import Path

import yaml

from gecx_adk.topology import validate_guardrail_transfers
from .source import Export
from .python_tools import adapt_python_tool

HOOKS = {
    "beforeAgentCallbacks": "before_agent_callback", "afterAgentCallbacks": "after_agent_callback",
    "beforeModelCallbacks": "before_model_callback", "afterModelCallbacks": "after_model_callback",
    "beforeToolCallbacks": "before_tool_callback", "afterToolCallbacks": "after_tool_callback",
}
REFERENCE = re.compile(r"\{@(AGENT|TOOL):\s*([^}]+?)\s*\}", re.I)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def collect(items):
    result = {}
    for item in items:
        name = item["displayName"]
        if name in result:
            raise ValueError(f"Duplicate display name: {name}")
        result[name] = item
    return result


def ids_for(names):
    result = {}
    reserved = {"user", "model", "system", "root_agent", "app", "runtime", "Path", "LlmAgent", "Runtime"}
    for name in sorted(names):
        stem = re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower() or "agent"
        if stem[0].isdigit() or keyword.iskeyword(stem) or stem in reserved:
            stem = "agent_" + stem
        key = stem
        while key in result.values():
            key += "_" + hashlib.sha256(name.encode()).hexdigest()[:8]
        result[name] = key
    return result


def postorder(agents, root):
    if root not in agents:
        raise ValueError(f"Unknown rootAgent: {root!r}")
    seen, active, order = set(), set(), []
    def visit(name, parent):
        if name not in agents:
            raise ValueError(f"{parent} refers to missing child {name}")
        if name in active:
            raise ValueError(f"Cycle in agent hierarchy at {name}")
        if name in seen:
            raise ValueError(f"Repeated child {name} under {parent}; ADK requires one parent per instance")
        active.add(name)
        seen.add(name)
        for child in agents[name].get("childAgents", []):
            visit(child, name)
        active.remove(name)
        order.append(name)
    visit(root, None)
    missing = set(agents) - seen
    if missing:
        raise ValueError(f"Agents unreachable from {root}: {sorted(missing)}")
    return order


def migrate(src, out, override_model=None, progress=None):
    out = Path(out).absolute()
    if not out.name.isidentifier() or keyword.iskeyword(out.name):
        raise ValueError("Use a Python package name for the output directory")
    if out.name in {"gecx_migrator", "gecx_adk", "google"}:
        raise ValueError("Choose an output package name distinct from installed dependencies")
    if out.exists():
        raise ValueError(f"Output already exists: {out}")
    source_path = Path(src).resolve()
    if source_path.is_dir() and out.resolve().is_relative_to(source_path):
        raise ValueError("Place the generated project outside the source export")
    source = Export(src)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as staging:
            dest = Path(staging) / out.name
            dest.mkdir()
            report = generate(source, dest, override_model, progress)
            if out.exists():
                raise ValueError(f"Output already exists: {out}")
            os.rename(dest, out)
        return report
    finally:
        source.close()


def generate(source, dest, override_model, progress=None):
    progress = progress or (lambda message: None)
    app = next(source.resources(None))
    agents = collect(source.resources("agents"))
    guards = collect(source.resources("guardrails"))
    tool_definitions = collect(source.resources("tools"))
    toolsets = collect(source.resources("toolsets"))
    names = ids_for(agents)
    guard_ids = ids_for(guards)
    root = app.get("rootAgent")
    order = postorder(agents, root)
    progress(f"Parsed {len(agents)} agents, {len(tool_definitions)} tools, {len(toolsets)} toolsets and {len(guards)} guardrails.")
    effective_model = {root: dict(app.get("modelSettings") or {})}
    for name in reversed(order):
        effective_model[name].update(agents[name].get("modelSettings") or {})
        for child in agents[name].get("childAgents", []):
            effective_model[child] = effective_model[name].copy()
    report = {"agents": names, "migrated_python_tools": {}, "deferred_tools": {}, "review": [], "blockers": []}
    variables = {item["name"]: item["default"] for item in app.get("variableDeclarations", [])
                 if "default" in item}
    config = {"aliases": names, "defaults": variables, "agents": {}, "transfers": [],
              "guards": {"application": app.get("guardrails", []), "agents": {}, "definitions": guards}}
    prompts = dest / "instructions"
    prompts.mkdir()

    # Preserve definitions for manual work; they may contain sensitive configuration.
    integrations = {"tools": tool_definitions, "toolsets": toolsets}
    for ext in ("json", "yaml", "yml"):
        path = f"environment.{ext}"
        if str(source.root / path) in source.names:
            body = source.text(path)
            integrations["environment"] = json.loads(body) if ext == "json" else yaml.safe_load(body)
            break
    write_json(dest / "source_integrations.json", integrations)
    integration_ids = ids_for(tool_definitions)
    generated_tools = {}
    for name, definition in tool_definitions.items():
        spec = definition.get("pythonFunction")
        if not spec:
            continue
        code = source.body(spec.get("pythonCode", ""), (".py",))
        function = spec.get("name", "")
        try:
            if function in {item[1] for item in generated_tools.values()}:
                raise ValueError(f"duplicate ADK tool function name {function!r}")
            adapted = adapt_python_tool(code, function)
        except (ValueError, SyntaxError) as err:
            report["review"].append(f"{name}: Python tool requires manual adaptation: {err}")
            adapted = None
        folder = dest / "tools"
        folder.mkdir(exist_ok=True)
        (folder / "__init__.py").touch()
        (folder / (integration_ids[name] + "_original.txt")).write_text(code, encoding="utf-8")
        if adapted is not None:
            module = integration_ids[name]
            (folder / (module + ".py")).write_text(adapted, encoding="utf-8")
            generated_tools[name] = (module, function)
            report["migrated_python_tools"][name] = {"function": function, "file": f"tools/{module}.py",
                                                        "review": "Review and trust this code before importing or running it."}
            progress(f"Adapted Python tool: {name}")
        else:
            progress(f"Deferred Python tool requiring manual review: {name}")

    def instruction(value, owner):
        def reference(m):
            kind, target = m[1].upper(), m[2].strip()
            if kind == "AGENT":
                if target not in names:
                    raise ValueError(f"Unknown agent reference {target!r} in {owner}")
                return names[target]
            if target in generated_tools:
                return generated_tools[target][1]
            tools = report["deferred_tools"].setdefault(owner, {})
            refs = tools.setdefault("instruction_references", [])
            if target not in refs:
                refs.append(target)
            return m[0]  # Keep tool references editable for the later tools migration.
        return REFERENCE.sub(reference, source.body(value, (".txt", ".md")))

    (prompts / "global.txt").write_text(instruction(app.get("globalInstruction"), "application"), encoding="utf-8")

    def callback(definition, outfile, hook):
        code = source.body(definition.get("pythonCode", ""), (".py",))
        outfile.parent.mkdir(parents=True, exist_ok=True)
        outfile.write_text(code, encoding="utf-8")
        record = {k: v for k, v in definition.items() if k != "pythonCode"}
        record["file"] = outfile.relative_to(dest).as_posix()
        record["function"] = hook
        if not record.get("disabled"):
            compile(code, str(outfile), "exec")  # Syntax only. Never import exported code here.
        return record

    lines = ["from pathlib import Path", "from google.adk.agents import LlmAgent",
             "from gecx_adk.runtime import Runtime", "from .adapters import DETECTORS", "",
             "runtime = Runtime(Path(__file__).parent, DETECTORS)", ""]
    attached_names = {name for agent in agents.values() for name in agent.get("tools", [])}
    for name, (module, function) in generated_tools.items():
        if name in attached_names:
            lines.append(f"from .tools.{module} import {function} as _tool_{module}")
    lines.append("")
    for original in order:
        agent = agents[original]
        key = names[original]
        for field in ("remoteA2aAgent", "remoteDialogflowAgent"):
            if agent.get(field):
                raise ValueError(f"{original}: {field} requires a remote agent adapter")
        tools = {"tools": [name for name in agent.get("tools", []) if name not in generated_tools],
                 "toolsets": agent.get("toolsets", [])}
        tools = {k: v for k, v in tools.items() if v}
        if tools:
            report["deferred_tools"].setdefault(key, {}).update(tools)
        (prompts / (key + ".txt")).write_text(instruction(agent.get("instruction"), key), encoding="utf-8")
        bindings = agent.get("guardrails", [])
        config["guards"]["agents"][key] = bindings
        hooks = {}
        for field, hook in HOOKS.items():
            if agent.get(field):
                hooks[hook] = [callback(cb, dest / "callbacks" / key / f"{hook}_{i}.py", hook)
                               for i, cb in enumerate(agent[field])]
        config["agents"][key] = {"callbacks": hooks}
        for index, rule in enumerate(agent.get("transferRules", [])):
            child = rule.get("childAgent")
            if child not in agent.get("childAgents", []):
                raise ValueError(f"{original}: handoff target {child!r} is not a direct child")
            cfg = dict(rule, parent=key, childAgent=names[child])
            for branch in ("deterministicTransfer", "disablePlannerTransfer"):
                condition = cfg.get(branch, {}).get("pythonCodeCondition")
                if condition:
                    cfg[branch]["pythonCodeCondition"] = callback(condition,
                        dest / "callbacks" / key / f"handoff_{index}.py", "should_trigger_transfer_callback")
            config["transfers"].append(cfg)
        model = override_model or effective_model[original].get("model")
        if not model:
            raise ValueError(f"{original}: no exported model; pass --model MODEL")
        config["agents"][key]["model_settings"] = {k: v for k, v in effective_model[original].items() if k != "model"}
        children = ", ".join(names[ch] for ch in agent.get("childAgents", []))
        attached_tools = ", ".join("_tool_" + generated_tools[name][0] for name in agent.get("tools", [])
                                   if name in generated_tools)
        lines += [f"{key} = LlmAgent(", f"    name={key!r},", f"    description={agent.get('description', '')!r},",
                  f"    sub_agents=[{children}],", f"    tools=[{attached_tools}],", "    disallow_transfer_to_peers=True,",
                  f"    **runtime.bind({key!r}, model={model!r}),", ")", ""]
        progress(f"Generated agent: {original}")
    for label, bindings in [("application", config["guards"]["application"]), *config["guards"]["agents"].items()]:
        for name in bindings:
            if name not in guards:
                raise ValueError(f"{label}: missing guardrail {name!r}")
    targets = {names[name]: {names[child] for child in agent.get("childAgents", [])}
               for name, agent in agents.items()}
    for parent, agent in agents.items():
        for child in agent.get("childAgents", []):
            targets[names[child]].add(names[parent])
    for name, available in targets.items():
        if available:
            available.add(name)
    validate_guardrail_transfers(config["guards"], names, targets)
    for name, guard in guards.items():
        for field, hook in HOOKS.items():
            single = field[:-1]
            if single in guard.get("codeCallback", {}):
                cb = guard["codeCallback"][single]
                guard["codeCallback"][single] = callback(cb, dest / "callbacks" / "_guards" / guard_ids[name] / f"{hook}.py", hook)
        for section in (guard.get("llmPolicy", {}), guard.get("llmPromptSecurity", {}).get("customPolicy", {}),
                        guard.get("action", {}).get("generativeAnswer", {})):
            if "prompt" in section:
                section["prompt"] = source.body(section["prompt"], (".txt", ".md"))
        if any(v.get("category") in {"HARM_CATEGORY_PROFANITY", "HARM_CATEGORY_TOXIC"}
               for v in guard.get("modelSafety", {}).get("safetySettings", [])):
            report["review"].append(f"{name}: supply a detector for CES-specific model safety categories")
            if guard.get("enabled") and (name in config["guards"]["application"] or
                    any(name in bindings for bindings in config["guards"]["agents"].values())):
                report["blockers"].append(f"{name}: supply a detector for CES-specific model safety categories before startup")
        if "llmPolicy" in guard and not guard["llmPolicy"].get("allowShortUtterance"):
            report["review"].append(f"{name}: short utterances are also screened in ADK")
        if guard.get("supervisor") or ("llmPromptSecurity" in guard and not (
                guard["llmPromptSecurity"].get("customPolicy") or
                guard["llmPromptSecurity"].get("defaultSettings", {}).get("defaultPromptTemplate"))):
            report["review"].append(f"{name}: supply a detector in adapters.py when enabled and attached")
            if guard.get("enabled") and (name in config["guards"]["application"] or
                    any(name in bindings for bindings in config["guards"]["agents"].values())):
                report["blockers"].append(f"{name}: supply a compatible detector in adapters.py before startup")
        if "generativeAnswer" in guard.get("action", {}) and not guard["action"]["generativeAnswer"].get("prompt"):
            message = f"{name}: supply a generativeAnswer prompt before startup when enabled and attached"
            report["review"].append(message)
            if guard.get("enabled") and (name in config["guards"]["application"] or
                    any(name in bindings for bindings in config["guards"]["agents"].values())):
                report["blockers"].append(message)
        if guard.get("contentFilter", {}).get("matchType") == "SENSITIVE_WORDS":
            report["review"].append(f"{name}: supply a sensitive-word detector in adapters.py")
            if guard.get("enabled") and (name in config["guards"]["application"] or
                    any(name in bindings for bindings in config["guards"]["agents"].values())):
                report["blockers"].append(f"{name}: supply a sensitive-word detector before startup")
    lines.append(f"root_agent = {names[root]}")
    lines.append("runtime.validate_transfers(root_agent)")
    (dest / "agent.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (dest / "__init__.py").write_text("from . import agent\n", encoding="utf-8")
    (dest / "adapters.py").write_text(
        '"""Optional project extensions. See the migrator README for signatures."""\n'
        'DETECTORS = {}\n', encoding="utf-8")
    write_json(dest / "guardrails.json", config.pop("guards"))
    write_json(dest / "bindings.json", config)
    write_json(dest / "migration_report.json", report)
    sections = ["# Migration report", "", f"Agents generated: {len(names)}", "",
                "## Python tools generated", ""]
    sections += [f"- {name}: {record['file']} (review before running)" for name, record in report["migrated_python_tools"].items()] or ["- None"]
    sections += ["", "## Deferred integrations", ""]
    sections += [f"- {owner}: {json.dumps(items, ensure_ascii=False)}" for owner, items in report["deferred_tools"].items()] or ["- None"]
    sections += ["", "## Startup blockers", ""]
    sections += [f"- {item}" for item in report["blockers"]] or ["- None detected; configuration and credentials still require review."]
    sections += ["", "## Review", ""]
    sections += [f"- {item}" for item in report["review"]] or ["- None recorded."]
    sections += ["", "Generated code has not been validated for behavioral parity. Review source_integrations.json and the original export for configuration, credentials, and other unsupported features.", ""]
    (dest / "MIGRATION_REPORT.md").write_text("\n".join(sections), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Export ZIP or extracted directory")
    parser.add_argument("output", help="New ADK package directory, e.g. agents/my_agent")
    parser.add_argument("--model", help="Override all source agents' model IDs")
    args = parser.parse_args()
    print("Reading export and validating agent hierarchy...", flush=True)
    try:
        report = migrate(args.source, args.output, args.model, progress=lambda message: print(message, flush=True))
    except (ValueError, KeyError, OSError, SyntaxError, yaml.YAMLError, zipfile.BadZipFile) as err:
        parser.exit(2, f"Migration failed: {err}\n")
    print(f"Generated {len(report['agents'])} agents in {args.output}. See migration_report.json.")
    print(f"Python tools generated: {len(report['migrated_python_tools'])}; "
          f"agents with deferred integrations: {len(report['deferred_tools'])}; "
          f"startup blockers: {len(report['blockers'])}. See MIGRATION_REPORT.md.")
    for item in report["blockers"]:
        print(f"BLOCKED: {item}")
    for item in report["review"]:
        print(f"Review: {item}")
    if report["deferred_tools"]:
        print("Unsupported tool attachments are inventoried only; their execution is deferred.")

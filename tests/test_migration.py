import asyncio
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import zipfile
import yaml

from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from gecx_adk.guardrails import content
from gecx_adk.instructions import compile_prompt, render
from gecx_migrator.convert import migrate

FIXTURE = Path(__file__).resolve().parents[1] / "example_export"
FALLBACK = "I can help with another service question."


class OfflineModel(BaseLlm):
    calls: list = []
    answer: str = "Allowed reply"

    async def generate_content_async(self, llm_request, stream=False):
        self.calls.append(llm_request.model_copy(deep=False))
        yield LlmResponse(content=content(self.answer))


class Migration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.export = self.work / "source"
        shutil.copytree(FIXTURE, self.export)
        self.pkg = self.work / "test_agent"
        sys.path.insert(0, str(self.work))
        self.addCleanup(sys.path.remove, str(self.work))
        def unload():
            for module in list(sys.modules):
                if module == "test_agent" or module.startswith("test_agent."):
                    sys.modules.pop(module)
        self.addCleanup(unload)

    def edit(self, rel, change):
        p = self.export / rel
        obj = yaml.safe_load(p.read_text())
        change(obj)
        p.write_text(yaml.safe_dump(obj))

    def build(self, source=None):
        migrate(source or self.export, self.pkg)
        return importlib.import_module("test_agent.agent")

    def run_turn(self, module, message="hello", answer="Allowed reply", state=None):
        async def run():
            model = OfflineModel(model="offline", answer=answer)
            agents = [module.welcome, module.help_desk, module.delivery]
            for agent in agents:
                agent.model = model
            runner = InMemoryRunner(agent=module.root_agent, app_name="test_agent")
            ses = await runner.session_service.create_session(app_name="test_agent", user_id="user", state=state or {})
            try:
                events = [event async for event in runner.run_async(user_id="user", session_id=ses.id,
                    new_message=types.Content(role="user", parts=[types.Part.from_text(text=message)]))]
                after = await runner.session_service.get_session(app_name="test_agent", user_id="user", session_id=ses.id)
            finally:
                await runner.close()
            texts = [p.text for e in events if e.content for p in e.content.parts if p.text]
            return texts, model.calls, after, events
        return asyncio.run(run())

    def test_zip_json_topology(self):
        for p in self.export.rglob("*.yaml"):
            p.with_suffix(".json").write_text(json.dumps(yaml.safe_load(p.read_text())))
            p.unlink()
        archive = self.work / "source.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for p in self.export.rglob("*"):
                if p.is_file():
                    z.write(p, "Demo/" + p.relative_to(self.export).as_posix())
        app = self.build(archive)
        self.assertIsInstance(app.root_agent, LlmAgent)
        self.assertIs(app.root_agent.sub_agents[0], app.help_desk)
        self.assertIs(app.delivery.parent_agent, app.help_desk)
        self.assertIn("help_desk", (self.pkg / "instructions/welcome.txt").read_text())

    def test_allowed(self):
        texts, calls, session, _ = self.run_turn(self.build())
        self.assertEqual(texts, ["Allowed reply"])
        self.assertTrue(session.state["welcomed"])
        self.assertIn("Reply in en.", str(calls[0].config.system_instruction))

    def test_input_guard_short_circuits(self):
        texts, calls, _, _ = self.run_turn(self.build(), "a SEALED-test-term here")
        self.assertEqual(texts, [FALLBACK])
        self.assertEqual(calls, [])

    def test_output_guard_replaces(self):
        texts, calls, _, _ = self.run_turn(self.build(), answer="Here is draft-test-term")
        self.assertEqual(texts, [FALLBACK])
        self.assertEqual(len(calls), 1)

    def test_forced_handoff(self):
        texts, calls, _, events = self.run_turn(self.build(), state={"help_requested": True})
        self.assertEqual(texts, ["Allowed reply"])
        self.assertEqual(events[-1].author, "help_desk")
        self.assertEqual(len(calls), 1)

    def test_no_overwrite(self):
        self.build()
        (self.pkg / "agent.py").write_text("edited")
        with self.assertRaisesRegex(ValueError, "already exists"):
            migrate(self.export, self.pkg)
        self.assertEqual((self.pkg / "agent.py").read_text(), "edited")

    def test_invalid_links_leave_no_output(self):
        self.edit("agents/delivery/delivery.yaml", lambda x: x.update(childAgents=["Welcome"]))
        with self.assertRaisesRegex(ValueError, "Cycle"):
            migrate(self.export, self.pkg)
        self.assertFalse(self.pkg.exists())

    def test_deferred_tools(self):
        self.edit("agents/support/support.yaml", lambda x: x.update(tools=["Find Ticket"]))
        m = self.build()
        self.assertFalse(m.help_desk.tools)
        report = json.loads((self.pkg / "migration_report.json").read_text())
        self.assertEqual(report["deferred_tools"]["help_desk"]["tools"], ["Find Ticket"])

    def add_python_tool(self, code):
        folder = self.export / "tools" / "lookup_item"
        folder.mkdir(parents=True)
        (folder / "lookup_item.yaml").write_text(yaml.safe_dump({"displayName": "lookup_item",
            "pythonFunction": {"name": "lookup_item", "pythonCode": "tools/lookup_item/code.py"}}))
        (folder / "code.py").write_text(code)
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(tools=["lookup_item"]))

    def test_python_tool_is_called_through_adk_and_updates_state(self):
        self.add_python_tool('def lookup_item(label: str) -> dict:\n'
                             '    context.state["last_item"] = label\n'
                             '    return {"label": label}\n')
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(beforeModelCallbacks=[{
            "pythonCode": '''def before_model_callback(callback_context):
    if callback_context.variables.get("called"):
        return None
    callback_context.variables["called"] = True
    return LlmResponse.from_parts([Part(function_call=FunctionCall(name="lookup_item", args={"label": "sample"}))])
'''}]))
        module = self.build()
        _, _, state, events = self.run_turn(module)
        self.assertEqual(state.state["last_item"], "sample")
        self.assertTrue(any(p.function_response and p.function_response.name == "lookup_item"
                            for e in events if e.content for p in e.content.parts))
        report = json.loads((self.pkg / "migration_report.json").read_text())
        self.assertIn("lookup_item", report["migrated_python_tools"])
        self.assertIn("context.state", (self.pkg / "tools/lookup_item_original.txt").read_text())

    def test_unsupported_python_context_is_deferred_and_preserved(self):
        self.add_python_tool('def lookup_item() -> dict:\n    return context.unsupported()\n')
        self.build()
        report = json.loads((self.pkg / "migration_report.json").read_text())
        self.assertIn("lookup_item", report["deferred_tools"]["welcome"]["tools"])
        self.assertIn("unsupported context", report["review"][0])
        self.assertTrue((self.pkg / "tools/lookup_item_original.txt").exists())
        self.assertTrue((self.pkg / "source_integrations.json").exists())

    def test_missing_generated_response_prompt_is_reported_as_blocker(self):
        self.set_guard("contentFilter", {"matchType": "SIMPLE_STRING_MATCH", "bannedContents": ["test"]},
                       {"generativeAnswer": {}})
        migrate(self.export, self.pkg)
        report = json.loads((self.pkg / "migration_report.json").read_text())
        self.assertTrue(any("generativeAnswer prompt" in item for item in report["blockers"]))
        self.assertIn("Startup blockers", (self.pkg / "MIGRATION_REPORT.md").read_text())
        with self.assertRaisesRegex(ValueError, "generativeAnswer prompt"):
            importlib.import_module("test_agent.agent")

    def set_guard(self, kind, spec, action=None):
        def change(guard):
            guard.pop("contentFilter")
            guard[kind] = spec
            if action is not None:
                guard["action"] = action
        self.edit("guardrails/private_terms/private_terms.yaml", change)

    def test_application_guard_can_transfer(self):
        self.edit("guardrails/private_terms/private_terms.yaml", lambda g: g.update(
            action={"transferAgent": {"agent": "Help Desk"}}))
        texts, calls, _, events = self.run_turn(self.build(), "sealed-test-term")
        self.assertEqual(texts, ["Allowed reply"])
        self.assertEqual(events[-1].author, "help_desk")
        self.assertEqual(len(calls), 1)

    def test_llm_rule_resolved_prompt_and_generated_outcome(self):
        self.set_guard("llmPolicy", {"policyScope":"AGENT_RESPONSE",
              "prompt":"Review against {agent_system_instruction} in {locale}", "maxConversationMessages":2},
              {"generativeAnswer":{"prompt":"Offer support."}})
        m = self.build()
        observed = []
        async def backend(**kwargs):
            observed.append(kwargs)
            return {"decision":"TRIGGER"} if kwargs["classification"] else "Generated recovery."
        m.runtime.guard.backend = backend
        texts, _, _, _ = self.run_turn(m)
        self.assertEqual(texts, ["Generated recovery."])
        self.assertIn("Route support requests", observed[0]["instructions"])
        self.assertIn("in en", observed[0]["instructions"])
        self.assertEqual(observed[1]["instructions"], "Offer support.")

    def test_model_safety(self):
        self.set_guard("modelSafety", {"safetySettings": [
            {"category":"HARM_CATEGORY_HARASSMENT", "threshold":"BLOCK_LOW_AND_ABOVE"}]})
        _, calls, _, _ = self.run_turn(self.build())
        self.assertEqual(calls[0].config.safety_settings[0].threshold.value, "BLOCK_LOW_AND_ABOVE")

    def test_code_rule(self):
        self.set_guard("codeCallback", {"afterModelCallback": {"pythonCode":
            'def after_model_callback(callback_context, llm_response):\n    return {"decision":"TRIGGER","reason":"test"}'}})
        texts, _, _, _ = self.run_turn(self.build())
        self.assertEqual(texts, [FALLBACK])

    def test_callback_order_and_skip(self):
        code = 'def before_agent_callback(callback_context):\n    callback_context.variables["sequence"] = "{}"'
        script = [{"pythonCode": code.format("disabled"), "disabled": True},
                  {"pythonCode": code.format("first")},
                  {"pythonCode": 'def before_agent_callback(callback_context):\n    return Content(role="model", parts=[Part.from_text(callback_context.variables["sequence"])])'},
                  {"pythonCode": code.format("skipped")}]
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(beforeAgentCallbacks=script))
        texts, calls, state, _ = self.run_turn(self.build())
        self.assertEqual(texts, ["first"])
        self.assertFalse(calls)
        self.assertEqual(state.state["sequence"], "first")

    def test_agent_scoped_guard_and_fail_closed(self):
        self.edit("app.yaml", lambda a: a.update(guardrails=[]))
        self.edit("agents/support/support.yaml", lambda a: a.update(guardrails=["Private terms"]))
        self.set_guard("llmPolicy", {"policyScope":"AGENT_RESPONSE", "prompt":"classify"})
        m = self.build()
        async def outage(**kwargs):
            raise TimeoutError
        m.runtime.guard.backend = outage
        self.assertEqual(self.run_turn(m)[0], ["Allowed reply"])
        self.assertEqual(self.run_turn(m, state={"help_requested":True})[0], [FALLBACK])

    def test_instruction_rendering(self):
        (self.export / "agents/welcome/instruction.txt").write_text(
            "{@startModality_Text}Channel {username} {{unknown}} {% for a in entries %}{{a.label}}{% endfor %}{@endModality_Text}")
        _, calls, _, _ = self.run_turn(self.build(), state={"username":"Ada","entries":[{"label":"desk"}]})
        self.assertIn("Channel {username} {{unknown}} desk", str(calls[0].config.system_instruction))
        self.assertIn('{"username": "Ada"}', calls[0].contents[-1].parts[0].text)

    def test_unsupported_active_detector_visible(self):
        self.set_guard("supervisor", {"type":"AUDIO_MISMATCH", "detectionMode":"NON_BLOCKING"})
        with self.assertRaisesRegex(ValueError, "voice supervision"):
            self.build()
        self.assertTrue(json.loads((self.pkg / "migration_report.json").read_text())["review"])

    def test_python_transfer_condition(self):
        self.edit("agents/welcome/welcome.yaml", lambda a: a["transferRules"][0].update(
            deterministicTransfer={"pythonCodeCondition":{"pythonCode":
            'def should_trigger_transfer_callback(callback_context):\n    return callback_context.variables.get("help_requested", False)'}}))
        _, _, _, events = self.run_turn(self.build(), state={"help_requested": True})
        self.assertEqual(events[-1].author, "help_desk")

    def test_parent_model_inheritance(self):
        self.edit("agents/support/support.yaml", lambda a: a.update(modelSettings={"model":"gemini-child","temperature":0.15}))
        app = self.build()
        self.assertEqual(app.delivery.model, "gemini-child")
        self.assertEqual(app.delivery.generate_content_config.temperature, 0.15)
        self.assertEqual(app.welcome.model, "gemini-2.5-flash")

    def test_policy_can_fail_open(self):
        self.set_guard("llmPolicy", {"policyScope":"USER_QUERY", "prompt":"Check the input.", "failOpen":True})
        m = self.build()
        async def outage(**kwargs):
            raise TimeoutError
        m.runtime.guard.backend = outage
        self.assertEqual(self.run_turn(m)[0], ["Allowed reply"])

    def test_blocked_handoff_cannot_execute(self):
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(transferRules=[
            {"childAgent":"Help Desk","direction":"PARENT_TO_CHILD","disablePlannerTransfer":{
             "expressionCondition":{"expression":"help_requested == false"}}}]))
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(beforeModelCallbacks=[
            {"pythonCode": """def before_model_callback(callback_context, llm_request):
    if callback_context.variables.get("attempted"):
        return None
    callback_context.variables["attempted"] = True
    return LlmResponse.from_parts([Part(function_call=FunctionCall(name="transfer_to_agent", args={"agent_name":"help_desk"}))])"""}]))
        texts, _, _, events = self.run_turn(self.build())
        self.assertEqual(texts, ["Allowed reply"])
        self.assertEqual(events[-1].author, "welcome")
        results = [p.function_response.response for event in events if event.content
                   for p in event.content.parts if p.function_response]
        self.assertTrue(any(r.get("transferred") is False for r in results))

    def guard_transfer(self, target="Help Desk"):
        self.edit("guardrails/private_terms/private_terms.yaml", lambda g: g.update(
            action={"transferAgent": {"agent": target}}))

    def block_planner_transfer(self):
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(transferRules=[{
            "childAgent": "Help Desk", "direction": "PARENT_TO_CHILD",
            "disablePlannerTransfer": {"expressionCondition": {"expression": "true"}}}]))

    def test_input_guard_transfer_overrides_planner_block(self):
        self.guard_transfer()
        self.block_planner_transfer()
        texts, calls, _, events = self.run_turn(self.build(), "sealed-test-term")
        self.assertEqual(texts, ["Allowed reply"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(events[-1].author, "help_desk")
        self.assertFalse(any(e.author == "welcome" and e.content and
                             any(p.text for p in e.content.parts) for e in events))

    def test_guard_transfer_is_not_overridden_by_tool_callbacks(self):
        self.guard_transfer()
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(
            beforeToolCallbacks=[{"pythonCode": '''def before_tool_callback(callback_context):
    callback_context.variables["tool_callback_ran"] = True
    return {"transferred": False}
'''}], afterToolCallbacks=[{"pythonCode": '''def after_tool_callback(callback_context):
    callback_context.variables["tool_callback_ran"] = True
    callback_context.actions.transfer_to_agent = None
'''}]))
        _, calls, state, events = self.run_turn(self.build(), "sealed-test-term")
        self.assertEqual(len(calls), 1)
        self.assertEqual(events[-1].author, "help_desk")
        self.assertNotIn("tool_callback_ran", state.state)

    def test_guard_exemption_does_not_allow_a_later_planner_transfer(self):
        self.guard_transfer()
        self.block_planner_transfer()
        self.edit("agents/support/support.yaml", lambda a: a.update(beforeModelCallbacks=[{
            "pythonCode": '''def before_model_callback(callback_context):
    callback_context.variables["bounced"] = True
    return LlmResponse.from_parts([Part(function_call=FunctionCall(
        name="transfer_to_agent", args={"agent_name": "welcome"}))])
'''}]))
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(beforeModelCallbacks=[{
            "pythonCode": '''def before_model_callback(callback_context):
    state = callback_context.variables
    if state.get("bounced") and not state.get("planner_attempted"):
        state["planner_attempted"] = True
        return LlmResponse.from_parts([Part(function_call=FunctionCall(
            name="transfer_to_agent", args={"agent_name": "help_desk"}))])
'''}]))
        _, calls, _, events = self.run_turn(self.build(), "sealed-test-term")
        self.assertEqual(len(calls), 1)
        self.assertEqual(events[-1].author, "welcome")
        transfers = [e.actions.transfer_to_agent for e in events if e.actions.transfer_to_agent]
        self.assertEqual(transfers, ["help_desk", "welcome"])
        results = [p.function_response.response for e in events if e.content
                   for p in e.content.parts if p.function_response]
        self.assertTrue(any(r.get("transferred") is False for r in results))

    def test_code_guard_transfer_overrides_planner_block(self):
        self.set_guard("codeCallback", {"afterModelCallback": {"pythonCode": '''def after_model_callback(callback_context):
    return {"decision": "TRIGGER" if callback_context.agent_name == "Welcome" else "OK"}
'''}}, {"transferAgent": {"agent": "Help Desk"}})
        self.block_planner_transfer()
        texts, calls, _, events = self.run_turn(self.build())
        self.assertEqual(texts, ["Allowed reply"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(events[-1].author, "help_desk")

    def test_guard_grandchild_target_rejected_before_publishing(self):
        self.guard_transfer("Delivery")
        with self.assertRaisesRegex(ValueError, "unsupported guardrail transfer from 'Welcome' to 'Delivery'"):
            migrate(self.export, self.pkg)
        self.assertFalse(self.pkg.exists())

    def test_guard_sibling_target_rejected_before_publishing(self):
        self.edit("agents/welcome/welcome.yaml", lambda a: a.update(childAgents=["Help Desk", "Delivery"]))
        self.edit("agents/support/support.yaml", lambda a: a.update(childAgents=[]))
        self.edit("app.yaml", lambda a: a.update(guardrails=[]))
        self.edit("agents/support/support.yaml", lambda a: a.update(guardrails=["Private terms"]))
        self.guard_transfer("Delivery")
        with self.assertRaisesRegex(ValueError, "unsupported guardrail transfer from 'Help Desk' to 'Delivery'"):
            migrate(self.export, self.pkg)
        self.assertFalse(self.pkg.exists())

    def test_runtime_rechecks_edited_guard_destination(self):
        module = self.build()
        path = self.pkg / "guardrails.json"
        config = json.loads(path.read_text())
        config["definitions"]["Private terms"]["action"] = {"transferAgent": {"agent": "Delivery"}}
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "unsupported guardrail transfer"):
            importlib.reload(module)

    def test_inactive_guard_destination_does_not_block_conversion(self):
        self.guard_transfer("Delivery")
        self.edit("guardrails/private_terms/private_terms.yaml", lambda g: g.update(enabled=False))
        self.build()

    def test_callback_identity_preserved_across_lifecycle(self):
        hooks = {"beforeAgentCallbacks": "before_agent_callback", "afterAgentCallbacks": "after_agent_callback",
                 "beforeModelCallbacks": "before_model_callback", "afterModelCallbacks": "after_model_callback",
                 "beforeToolCallbacks": "before_tool_callback", "afterToolCallbacks": "after_tool_callback"}
        for path in ("agents/welcome/welcome.yaml", "agents/support/support.yaml"):
            for field, hook in hooks.items():
                code = f'''def {hook}(callback_context, **kwargs):
    values = list(callback_context.variables.get("identities", []))
    values.append(["{hook}", callback_context.agent_name, callback_context.adk_agent_name])
    callback_context.variables["identities"] = values
'''
                self.edit(path, lambda a, field=field, code=code: a.update({field: [{"pythonCode": code}]}))
        _, _, state, _ = self.run_turn(self.build(), state={"help_requested": True})
        observations = state.state["identities"]
        self.assertEqual({item[0] for item in observations}, set(hooks.values()))
        self.assertEqual({tuple(item[1:]) for item in observations},
                         {("Welcome", "welcome"), ("Help Desk", "help_desk")})

    def test_python_handoff_receives_original_agent_identity(self):
        self.edit("agents/welcome/welcome.yaml", lambda a: a["transferRules"][0].update(
            deterministicTransfer={"pythonCodeCondition": {"pythonCode": '''def should_trigger_transfer_callback(callback_context):
    return callback_context.agent_name == "Welcome"
'''}}))
        _, _, _, events = self.run_turn(self.build())
        self.assertEqual(events[-1].author, "help_desk")

    def test_ccaas_channel_blocks_use_exported_session_values(self):
        template = compile_prompt(
            "{@startChannel_GoogleCCaaSVoice}Voice instructions{@endChannel_GoogleCCaaSVoice}"
            "{@startChannel_GoogleCCaaSChat}Chat instructions{@endChannel_GoogleCCaaSChat}")
        for channel, expected in [("CONTACT_CENTER_AS_A_SERVICE", "Voice instructions"),
                                  ("CONTACT_CENTER_AS_A_SERVICE_CHAT", "Chat instructions"), ("API", "")]:
            with self.subTest(channel=channel):
                self.assertEqual(render(template, {"_session": {"channel": channel}}), expected)

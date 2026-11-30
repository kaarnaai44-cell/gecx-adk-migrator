"""Migrate the bundled export and evaluate its routing without network calls."""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile

import yaml
from google.adk.models import BaseLlm, LlmResponse
from gecx_adk.guardrails import content
from gecx_migrator.convert import migrate


class OfflineModel(BaseLlm):
    async def generate_content_async(self, llm_request, stream=False):
        instruction = str(llm_request.config.system_instruction)
        yield LlmResponse(content=content("Help Desk handled the guarded request."
                          if "EVAL_AGENT:help_desk" in instruction else "Welcome handled the request."))


_work = tempfile.TemporaryDirectory(prefix="gecx-adk-eval-")
_base = Path(_work.name)
_source = _base / "source"
shutil.copytree(Path(__file__).resolve().parents[3] / "example_export", _source)

_guard_path = _source / "guardrails/private_terms/private_terms.yaml"
_guard = yaml.safe_load(_guard_path.read_text())
_guard["action"] = {"transferAgent": {"agent": "Help Desk"}}
_guard_path.write_text(yaml.safe_dump(_guard))

_welcome_path = _source / "agents/welcome/welcome.yaml"
_welcome = yaml.safe_load(_welcome_path.read_text())
_welcome["transferRules"] = [{"childAgent": "Help Desk", "direction": "PARENT_TO_CHILD",
    "disablePlannerTransfer": {"expressionCondition": {"expression": "true"}}}]
_welcome_path.write_text(yaml.safe_dump(_welcome))

_package = _base / "offline_migrated"
migrate(_source, _package)
for _name in ("welcome", "help_desk", "delivery"):
    _prompt = _package / "instructions" / f"{_name}.txt"
    _prompt.write_text(_prompt.read_text() + f"\nEVAL_AGENT:{_name}\n")
_spec = importlib.util.spec_from_file_location("offline_migrated", _package / "__init__.py")
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
root_agent = _module.agent.root_agent
for _agent in (_module.agent.welcome, _module.agent.help_desk, _module.agent.delivery):
    _agent.model = OfflineModel(model="offline")

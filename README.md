# GECX to Python ADK migrator

Convert a CX Agent Studio application ZIP or extracted export into an editable Python ADK package. Run the converter once. After migration, maintain the generated Python, instruction files, callbacks, and guardrail JSON directly. The generated application imports the reusable `gecx_adk` runtime. It has no runtime dependency on the original export or on a GECX application.

## Try it

From the directory containing this README, use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[adk]"
gecx-migrate example_export agents/demo_service
python -m unittest discover -s tests -v
```

For your own export, choose a new directory with a valid Python package name.

```bash
gecx-migrate /path/to/export.zip agents/my_agent
```

The CLI uses exported model IDs and inherits missing settings through the parent hierarchy. Use `--model YOUR_ADK_MODEL_ID` when the export omits its model or the CES model ID is unavailable in your target. The converter refuses to overwrite a generated project, checks links before publishing output, and executes no exported Python during conversion.

Import the generated root with the parent directory on your Python path.

```python
from my_agent.agent import root_agent
```

For an interactive text session, configure the credentials and model access normally used by ADK, then run `adk run agents/my_agent`. The demo and offline tests use only synthetic service examples. The tests run actual ADK agents and events through an in-memory runner with a deterministic model. Live Gemini generation and classification require model access. The tested SDK version is Python ADK 2.14.1.

## Where to make future changes

| Generated file | Purpose |
| --- | --- |
| `agent.py` | One explicit `LlmAgent` for every source agent. Edit its description, model, and `sub_agents` here. |
| `instructions/global.txt`, `instructions/<agent>.txt` | Edit shared or agent-specific wording. Agent references are rewritten to their generated ADK names. |
| `guardrails.json` | Edit rule definitions, messages, thresholds, and app/agent attachments. |
| `callbacks/<agent>/` | Edit exported callback and Python handoff functions. |
| `bindings.json` | Callback order, per-agent settings, state defaults, original-name mappings, and directional handoff conditions. |
| `adapters.py` | Supply custom detectors when an export relies on a managed capability. |
| `migration_report.json` | Maps original names to ADK names and identifies deferred tools and items for review. |
| `MIGRATION_REPORT.md` | Human-readable overview of generated tools, deferred integrations, startup blockers and review items. |
| `tools/` | Adapted Python tools and their original source for comparison. |
| `source_integrations.json` | Exported tool and toolset definitions and environment configuration for manual integration. |

The converter accepts the documented directory layout with `app.json` or `app.yaml`, JSON or YAML agent and guardrail resources, and referenced instruction and callback files. The output keeps the GECX guardrail definition fields. App and agent attachment lists live next to the definitions. Reload the application after editing.

Generated packages now end `agent.py` with `runtime.validate_transfers(root_agent)` to check guardrail destinations against the constructed tree at startup. When upgrading an existing generated package, update the installed migrator/runtime and add that call after the `root_agent` assignment, or regenerate into a new output directory.

## Implemented behavior

- **Topology.** Construct children before parents and preserve child ordering. Rewrite agent references by display name. Condition-based transfers can use directional CEL expressions or the exported Python `should_trigger_transfer_callback`. An active disable rule intercepts planner calls to ADK's transfer tool. Cycles, shared children, unreachable agents and unresolved links produce an explicit conversion error. A generated tree uses child and parent routing with peer routing disabled. Enabled guardrail bindings must target an agent reachable directly from every attached agent; unsupported grandchild or cross-branch targets are rejected before output is published and checked again at startup.
- **Instructions.** Render global and local instructions on each model call. Handle plain text, static substitutions, common Jinja conditions, loops, macros, and modality/channel blocks. Tracked `{variables}` remain in the instructions. Their current values are added to the request in a state-update message. Only the current snapshot is injected. The local text runner defaults to API/TEXT. Pass a different `_session` object in session state when appropriate.
- **Callbacks.** Preserve all six per-agent lifecycle phases, their order, disabled entries and first-override behavior. Plain Python, common ADK data types, CES-style `callback_context.variables`, and `LlmResponse.from_parts` are supported. Exported callbacks, code guardrails and Python handoff conditions see the original display name in `callback_context.agent_name`; `callback_context.adk_agent_name` exposes the generated identifier. The runtime executes trusted exported Python locally under the host process identity. CES-specific network, sandbox, context and tool helpers may need edits to the individual callback. An incompatible callback identifies its source file when invoked.
- **Guards.** Implement input/output blocklists, model-based input security when a custom or exported default prompt is available, natural-language policies, native Gemini safety categories and callback guards. Natural-language policies accept history limits, session variables, resolved system instructions, an evaluator model and fail-open behavior. The default is to trigger on evaluator failure. All utterance lengths are checked because the CES short-utterance cutoff is unspecified. History uses visible conversation text.
- **Outcomes.** Support exact messages, transfer to an agent and a separate tool-free generated response. When multiple guards match, application bindings run before local bindings, in listed order. The first trigger supplies the outcome. Guardrail-issued transfers are bound to a specific invocation, source agent, destination and function-call ID. They bypass planner-disable rules and exported tool callbacks, so those cannot cancel the guardrail outcome. This exemption is consumed after execution and does not apply to later planner calls. Callbacks that emit a synchronous agent-level response support text outcomes. ADK after-agent events occur after model events. Use an output guard at the model phase when the original draft must be withheld. Transfer outcomes require a model hook. Generation failures propagate to the caller. Test generated fallback wording and behavior against local requirements.
- **Python tools.** Top-level Python functions with no implicit context usage, or with `context.state` access, are copied and attached to the corresponding agents. The converter uses Python's AST to replace `context.state` with the ADK `tool_context.state`; it retains the original source beside the adapted version. Tool names in instructions are rewritten when necessary. Unsupported context APIs, existing context parameters and duplicate function names require manual migration and remain deferred. Review function signatures, dependencies, imports, authentication, state and behavior before running: successful conversion is not proof of parity.
- **Other tools.** Built-in, datastore, MCP and other non-Python tools are not attached or executed. Their attachments and instruction references are listed in the report, and exported definitions and environment configuration are preserved in `source_integrations.json`. Journeys depending on them need manual implementation. Keep the original export for other referenced files and configuration.

## Parity boundaries

This release targets complete text turns through `run_async` with `StreamingMode.NONE`. Blocking rules inspect a full candidate. The runner rejects streaming modes on agent entry. Live voice, token-stream release, audio supervisors, and non-blocking intervention need channel-specific integration. Cases that depend on native CES detectors, CES-only safety categories or a default security prompt absent from the export require an adapter. Enabled, attached unsupported controls fail at startup.

An enabled `generativeAnswer` without an exported prompt also requires a prompt before startup; managed GECX wording cannot be reconstructed from an empty definition. The CLI and migration report flag known startup blockers, but they do not guarantee that an application will start or behave equivalently. The report is an inventory, not a substitute for testing.

**Trust and sensitive data:** Conversion parses and compiles Python without executing it. Importing a generated application executes attached Python tool modules with the host process's permissions; callbacks execute when invoked. Only import or run trusted exports after reviewing their code. Generated files, including `source_integrations.json`, can contain sensitive source, endpoints, certificates or credentials. Keep exports and generated packages out of public repositories unless reviewed and sanitized.

Register a custom detector by guardrail display name in `adapters.py`. Its sync or async callable accepts keyword arguments `context`, `side`, `text`, `instruction`, `response`, and `rule`, or the subset it needs. Return a dictionary with `decision` equal to `OK` or `TRIGGER`. An adapter can implement an application-specific blocking supervisor or supply an equivalent prompt-security classifier. Non-blocking supervision remains unsupported.

GECX model-managed wording, default security classifiers, managed word lists and audio quality models are outside this package. CEL, Jinja and Python regular expressions use their local engine semantics. Test prompts that rely on undocumented CES rendering or regular-expression edge cases. The package does not migrate logging, audio settings, evaluation datasets, managed remote agents or deployment configuration.

## Offline routing evaluation

The bundled evaluation migrates a temporary copy of the example export, then replaces its models with a deterministic local model. It checks normal routing and guardrail routing with an active planner-disable rule. It makes no model API calls and does not measure live Gemini response quality.

```bash
uv run --extra adk --with 'google-adk[eval]==2.14.1' adk eval tests/eval/offline_agent tests/eval/regression.evalset.json --config_file_path tests/eval/criteria.json --print_detailed_results
```

## Source references

- [Google's CX Agent Studio export format](https://docs.cloud.google.com/gemini-enterprise-cx/cx-agent-studio/reference/export)
- [GECX guardrail schema](https://docs.cloud.google.com/gemini-enterprise-cx/cx-agent-studio/reference/rest/v1/projects.locations.apps.guardrails)
- [GECX handoff rules](https://docs.cloud.google.com/gemini-enterprise-cx/cx-agent-studio/handoff)
- [GECX instruction template and state behavior](https://docs.cloud.google.com/gemini-enterprise-cx/cx-agent-studio/modular-components)
- [Python ADK callback types](https://adk.dev/callbacks/types-of-callbacks/)

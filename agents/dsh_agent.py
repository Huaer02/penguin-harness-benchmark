"""DeepSeek Harness (DSH) Harbor Adapter (`dsh_agent:DSHAgent`).

Runs a multi-turn tool-using GPU kernel optimization harness inside the Harbor container:
- Supports `bash`, `read_file`, and `write_file` tools across up to `max_turns` turns.
- Encourages multi-turn iterative profiling with `kb-eval info|compile|check|bench|profile`.
- Accepts `--ak agent_state_tar=<path>` and `--ak skill_md=<path>` via `RSIStateMixin`.
- Resolves model credentials from environment (`DEEPSEEK_API_KEY` / `OPENAI_API_KEY`) or
  from the host's PenguinHarness model table (`penguin_agent.host_config.read_model_entry`)
  without ever logging secrets.
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Any, override

from pydantic import Field

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from state_mixin import RSIStateMixin


DSH_IN_CONTAINER_RUNNER = r'''#!/usr/bin/env python3
"""In-container multi-turn DeepSeek Harness (DSH) execution loop."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from openai import OpenAI

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a non-interactive bash command in /workspace (e.g., kb-eval info, kb-eval compile, kb-eval check, kb-eval bench, kb-eval profile).",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string", "description": "Shell command to execute."}
                },
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write complete file content to a path (e.g., /workspace/model_new.py).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
]


def run_tool(name: str, args: dict) -> str:
    try:
        if name == "bash":
            proc = subprocess.run(
                args.get("cmd", ""),
                shell=True,
                cwd="/workspace",
                capture_output=True,
                text=True,
                timeout=300,
            )
            out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            return f"[exit_code={proc.returncode}]\n{out[-12000:]}"
        if name == "write_file":
            p = Path(args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"], encoding="utf-8")
            return f"Wrote {len(args['content'])} bytes to {p}"
        if name == "read_file":
            p = Path(args["path"])
            if not p.exists():
                return f"Error: file not found: {p}"
            return p.read_text(encoding="utf-8", errors="replace")[:16000]
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Tool execution error: {e}"


def main() -> int:
    instruction = Path("/opt/dsh/instruction.md").read_text(encoding="utf-8")
    model_id = os.environ["DSH_MODEL_ID"]
    base_url = os.environ.get("DSH_BASE_URL") or None
    api_key = os.environ.get("DSH_API_KEY") or "EMPTY"
    max_turns = int(os.environ.get("DSH_MAX_TURNS", "30"))

    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = [
        {
            "role": "system",
            "content": (
                "You are DeepSeek Harness (DSH), an expert GPU kernel optimization agent running on an "
                "NVIDIA A100-SXM4-40GB GPU. Iteratively inspect /workspace/model.py, run `kb-eval info`, "
                "write `/workspace/model_new.py` (`class ModelNew(nn.Module)`), and verify/optimize with "
                "`kb-eval compile`, `kb-eval check`, `kb-eval bench`, and `kb-eval profile`. "
                "Stop once your custom CUDA or Triton kernel passes `kb-eval check` and achieves high speedup."
            ),
        },
        {"role": "user", "content": instruction},
    ]

    log_dir = Path("/logs/agent")
    log_dir.mkdir(parents=True, exist_ok=True)
    trace_file = log_dir / "dsh_events.jsonl"
    metrics = {"n_input_tokens": 0, "n_output_tokens": 0, "n_cache_tokens": 0, "turns": 0}
    t0 = time.time()

    with trace_file.open("w", encoding="utf-8") as tf:
        for turn in range(1, max_turns + 1):
            metrics["turns"] = turn
            resp = client.chat.completions.create(
                model=model_id,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            usage = getattr(resp, "usage", None)
            if usage:
                metrics["n_input_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
                metrics["n_output_tokens"] += getattr(usage, "completion_tokens", 0) or 0

            msg = resp.choices[0].message
            assistant_entry = {"role": "assistant", "content": msg.content or ""}
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ]
            messages.append(assistant_entry)
            tf.write(json.dumps({"turn": turn, "assistant": assistant_entry}) + "\n")
            tf.flush()

            if not tool_calls:
                break

            for tc in tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    fn_args = {}
                result_str = run_tool(fn_name, fn_args)
                tool_msg = {"role": "tool", "tool_call_id": tc.id, "content": result_str}
                messages.append(tool_msg)
                tf.write(json.dumps({"turn": turn, "tool": fn_name, "args": fn_args, "output": result_str[:4000]}) + "\n")
                tf.flush()

    metrics["wall_seconds"] = round(time.time() - t0, 3)
    (log_dir / "dsh_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


class DSHOptions(InstalledAgentOptions):
    max_turns: int = Field(default=30, description="Maximum tool-use turns per task.")
    agent_state_tar: str | None = Field(
        default=None,
        description="Host path to an evolved Agent State .tar.gz (AGENTS.md + skills/*/SKILL.md).",
    )
    skill_md: str | None = Field(
        default=None,
        description="Host path to an evolved SKILL.md file to inject into the task.",
    )
    host_penguin_home: str | None = Field(default=None)
    host_project_id: str | None = Field(default=None)


class DSHAgent(RSIStateMixin, BaseInstalledAgent):
    """DeepSeek Harness (DSH) Harbor adapter supporting multi-turn `kb-eval` & RSI evolution."""

    capabilities = AgentCapabilities(atif=False, resume=False)
    options_model = DSHOptions
    options: DSHOptions

    @staticmethod
    @override
    def name() -> str:
        return "dsh"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(environment, command="mkdir -p /opt/dsh /logs/agent")
        with tempfile.TemporaryDirectory(prefix="dsh-install-") as tmp:
            runner_path = Path(tmp) / "dsh_runner.py"
            runner_path.write_text(DSH_IN_CONTAINER_RUNNER, encoding="utf-8")
            await environment.upload_file(runner_path, "/opt/dsh/dsh_runner.py")
        await self.exec_as_root(environment, command="chmod 755 /opt/dsh/dsh_runner.py")

    def _resolve_credentials(self) -> tuple[str, str, str]:
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Model name must be <provider>/<model_id>")
        provider, model_id = self.model_name.split("/", 1)
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        base_url = os.environ.get("DEEPSEEK_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""

        if not api_key:
            try:
                from penguin_agent import host_config

                entry = host_config.read_model_entry(
                    provider,
                    model_id,
                    root=self.options.host_penguin_home,
                    project=self.options.host_project_id,
                    require_key=False,
                )
                api_key = str(entry.get("api_key") or "")
                base_url = str(entry.get("base_url") or "")
            except Exception:
                pass

        if not base_url and provider == "deepseek":
            base_url = "https://api.deepseek.com/v1"
        return model_id, api_key, base_url

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        augmented = await self.inject_rsi_state(instruction, environment)
        with tempfile.TemporaryDirectory(prefix="dsh-run-") as tmp:
            inst_path = Path(tmp) / "instruction.md"
            inst_path.write_text(augmented, encoding="utf-8")
            await environment.upload_file(inst_path, "/opt/dsh/instruction.md")

        model_id, api_key, base_url = self._resolve_credentials()
        env = {
            "DSH_MODEL_ID": model_id,
            "DSH_API_KEY": api_key,
            "DSH_BASE_URL": base_url,
            "DSH_MAX_TURNS": str(self.options.max_turns),
        }
        await self.exec_as_agent(environment, command="python3 /opt/dsh/dsh_runner.py", env=env)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        metrics_file = self.logs_dir / "dsh_metrics.json"
        if metrics_file.exists():
            try:
                data = json.loads(metrics_file.read_text(encoding="utf-8"))
                context.n_input_tokens = int(data.get("n_input_tokens", 0))
                context.n_output_tokens = int(data.get("n_output_tokens", 0))
                context.n_cache_tokens = int(data.get("n_cache_tokens", 0))
                context.metadata = {"turns": data.get("turns"), "wall_seconds": data.get("wall_seconds")}
            except Exception:
                pass
        self.write_normalized_rsi_trajectory(context, harness_name="dsh")

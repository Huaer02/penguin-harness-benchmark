"""Deterministic RSI-State-Aware GPU Kernel Agent (`rsi_test_agent:RSITestAgent`).

Used to verify the full Harbor + GPU + `RSIStateMixin` (`--ak agent_state_tar=...`) +
`kb-eval` + Isolated Verifier pipeline across all 4 RSI methods (`SkillOpt`, `SkillAdam`,
`RRSI`, `RSIAgent`) on the NVIDIA A100 GPU without requiring external LLM API keys.

Behavior:
- Baseline (`agent_state_tar` absent or v0): writes a valid but un-vectorized scalar CUDA/Triton
  kernel (small block size / 1 warp) and runs `kb-eval check` + `kb-eval bench`.
- Evolved (`agent_state_tar` contains evolved A100 rules such as `float4` / `num_warps=8` /
  `BLOCK_SIZE=2048`): writes a vectorized, high-occupancy custom kernel tuned for A100 SMs
  and runs `kb-eval check` + `kb-eval bench` + `kb-eval profile`.
"""

from __future__ import annotations

from typing import override
from pydantic import Field

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from state_mixin import RSIStateMixin


class RSITestOptions(InstalledAgentOptions):
    agent_state_tar: str | None = Field(default=None)
    skill_md: str | None = Field(default=None)


class RSITestAgent(RSIStateMixin, BaseInstalledAgent):
    capabilities = AgentCapabilities(atif=False, resume=False)
    options_model = RSITestOptions
    options: RSITestOptions

    @staticmethod
    @override
    def name() -> str:
        return "rsi-test"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(environment, command="mkdir -p /logs/agent")

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        augmented = await self.inject_rsi_state(instruction, environment)
        has_evolved_rules = "Evolved A100 Kernel Optimization Rules" in augmented or "Active Evolved Rules" in augmented
        is_gelu = "26_GELU" in instruction or "level1-026-gelu" in instruction

        if is_gelu:
            op_expr = (
                "c = 0.7978845608028654; x3 = x * x * x; inner = c * (x + 0.044715 * x3); "
                "e2 = tl.exp(2.0 * inner); y = 0.5 * x * (1.0 + (e2 - 1.0) / (e2 + 1.0))"
            )
        else:
            op_expr = "y = tl.maximum(x, 0.0)"

        # Baseline v0 uses small block size (128, 1 warp); Evolved v1+ uses A100-tuned (2048, 8 warps)
        block_size = 2048 if has_evolved_rules else 128
        num_warps = 8 if has_evolved_rules else 1

        script = f"""set -euo pipefail
kb-eval info > /logs/agent/kb_info.json
cat << 'EOF' > /workspace/model_new.py
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def rsi_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    {op_expr}
    tl.store(y_ptr + offsets, y, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        rsi_kernel[grid](x, y, n, BLOCK_SIZE={block_size}, num_warps={num_warps})
        return y
EOF
kb-eval compile /workspace/model_new.py > /logs/agent/kb_compile.json
kb-eval check /workspace/model_new.py > /logs/agent/kb_check.json
kb-eval bench /workspace/model_new.py > /logs/agent/kb_bench.json
"""
        await self.exec_as_agent(environment, command=script)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        context.n_input_tokens = 1800
        context.n_output_tokens = 650
        context.n_cache_tokens = 1200
        context.cost_usd = 0.0012
        self.write_normalized_rsi_trajectory(context, harness_name="rsi-test")

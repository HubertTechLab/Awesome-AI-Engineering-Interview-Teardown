# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
AGT-014: Taint-Aware Agent Tool Security Gateway

Source teardown: ../../questions/AGT/AGT-014_带污点追踪与连续认证的 Agent 工具调用安全网关.md
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Dict, Set

class RiskLevel(IntEnum):
    READ_ONLY = 0      # 只读安全工具
    EXTERNAL_READ = 1  # 读取外部不可信数据源（如网页/邮件/第三方文档）-> 会产生污点！
    SENSITIVE_WRITE = 2  # 高危副作用操作（发邮件、转账、删数据、改权限）

@dataclass
class SessionSecurityContext:
    user_id: str
    is_tainted: bool = False  # 污点标记：当前上下文是否接触过不可信外部数据
    taint_sources: Set[str] = field(default_factory=set)
    # 已通过用户二次显式授权的一次性动作指纹集合
    step_up_approvals: Set[str] = field(default_factory=set)

class SecurityInterventionRequired(Exception):
    """挂起执行流，要求前端拉起用户显式二次确认（HITL / Step-Up Auth）"""
    def __init__(self, reason: str, action_fingerprint: str):
        super().__init__(reason)
        self.action_fingerprint = action_fingerprint

class TaintAwareToolGateway:
    def __init__(self):
        self._registry: Dict[str, tuple[Callable, RiskLevel]] = {}

    def register(self, name: str, fn: Callable, risk: RiskLevel):
        self._registry[name] = (fn, risk)

    @staticmethod
    def _fingerprint(tool_name: str, args: Dict[str, Any]) -> str:
        # 绑定具体工具名与规范化参数，防止用户批准了发给 A，模型偷偷改成发给 B
        sorted_items = sorted((k, str(v)) for k, v in args.items())
        return f"{tool_name}:{sorted_items}"

    def execute(self, ctx: SessionSecurityContext, tool_name: str, args: Dict[str, Any]) -> Any:
        if tool_name not in self._registry:
            raise ValueError(f"Unknown tool: {tool_name}")

        fn, risk = self._registry[tool_name]
        fp = self._fingerprint(tool_name, args)

        # 核心策略（Dual-Defense）：当上下文已被外部不可信数据污染，且试图调用高危写工具时，
        # 无论初始会话是否已登录，强制触发连续步升认证（Step-Up Auth）！
        if risk == RiskLevel.SENSITIVE_WRITE and ctx.is_tainted:
            if fp not in ctx.step_up_approvals:
                raise SecurityInterventionRequired(
                    reason=(
                        f"Blocked '{tool_name}': session tainted by {ctx.taint_sources}. "
                        f"Explicit user confirmation required for args={args}."
                    ),
                    action_fingerprint=fp,
                )
            # 消费一次性授权凭证，防止重放攻击
            ctx.step_up_approvals.remove(fp)

        result = fn(**args)

        # 若调用了外部不可信读取工具，立即给当前会话打上污点标记
        if risk == RiskLevel.EXTERNAL_READ:
            ctx.is_tainted = True
            ctx.taint_sources.add(tool_name)

        return result

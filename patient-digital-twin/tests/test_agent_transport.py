# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SDK adapter contracts; model services are never called."""
import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from patient_digital_twin.agent.assets import AssetValidationError


@pytest.mark.parametrize('budget_exhausted', [False, True])
def test_codex_streams_actual_sdk_notification_shape(monkeypatch, tmp_path, capsys, budget_exhausted):
    sdk = pytest.importorskip('openai_codex')
    from patient_digital_twin.agent.backends import run_codex
    from patient_digital_twin.agent.session import mcp_config
    captured = {}
    prompts, efforts = [], []
    publish = Mock(side_effect=[AssetValidationError('Invalid mesh'), None])

    class Turn:
        def stream(self):
            yield SimpleNamespace(method='item/agentMessage/delta', payload=SimpleNamespace(delta='done'))
            result = SimpleNamespace(status='completed', error=None)
            if budget_exhausted:
                result = SimpleNamespace(status='failed', error=SimpleNamespace(message='shared rollout token budget exhausted'))
            yield SimpleNamespace(method='turn/completed', payload=SimpleNamespace(turn=result))

        def interrupt(self):
            captured['interrupted'] = True

    class FakeCodex:
        def __init__(self, config):
            captured['config'] = config

        def __enter__(self):
            return self

        def __exit__(self, *args):
            captured['closed'] = True

        def thread_start(self, **kwargs):
            captured['thread'] = kwargs
            def turn(prompt, effort=None):
                prompts.append(prompt)
                efforts.append(effort)
                return Turn()
            return SimpleNamespace(turn=turn)

    monkeypatch.setattr(sdk, 'Codex', FakeCodex)
    monkeypatch.setenv('DISPLAY', ':77')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'never-forward-this')
    config = mcp_config()
    assert 'ANTHROPIC_API_KEY' not in config['env']
    if budget_exhausted:
        with pytest.raises(RuntimeError, match='token budget exhausted'):
            run_codex('inspect anatomy', tmp_path, config, token_budget=1000, publish=publish)
    else:
        run_codex('inspect anatomy', tmp_path, config, token_budget=1000, publish=publish)
    assert publish.call_count == (0 if budget_exhausted else 2)
    if not budget_exhausted:
        assert 'Invalid mesh' in prompts[1]
    assert 'done' in capsys.readouterr().out
    assert captured['closed']
    assert captured.get('interrupted', False) == budget_exhausted
    assert captured['thread']['sandbox'] == sdk.Sandbox.workspace_write
    # Codex defaults to GPT-6.2-Astra at low reasoning effort on every turn.
    assert captured['thread']['model'] == 'gpt-6.2-astra'
    assert efforts and all(effort == 'low' for effort in efforts)
    assert any('mcp_servers.blender.command' in item for item in captured['config'].config_overrides)
    assert any('mcp_servers.blender.args=' in item for item in captured['config'].config_overrides)
    assert 'mcp_servers.blender.tools.look.approval_mode="approve"' in captured['config'].config_overrides
    assert 'features.rollout_budget.enabled=true' in captured['config'].config_overrides
    assert 'features.rollout_budget.limit_tokens=1000' in captured['config'].config_overrides
    assert 'features.rollout_budget.reminder_at_remaining_tokens=[500, 250, 100]' in captured['config'].config_overrides
    assert not any('default_tools_approval_mode' in item for item in captured['config'].config_overrides)


@pytest.mark.parametrize(('backend', 'flag', 'value'), [
    ('codex', '--max-turns', '10'),
    ('codex', '--budget-usd', '5'),
    ('claude', '--token-budget', '1000'),
    ('codex', '--token-budget', '0'),
    ('codex', '--effort', 'turbo'),
    ('claude', '--effort', 'ultra'),
])
def test_backend_limits_rejected_before_editing(tmp_path, backend, flag, value):
    from patient_digital_twin.agent.__main__ import main

    with pytest.raises(SystemExit) as error:
        main(['--backend', backend, '--input', str(tmp_path / 'unused.usdc'),
              '--output', str(tmp_path / 'output'), flag, value, 'Edit the aorta.'])
    assert error.value.code == 2
    assert not (tmp_path / 'output').exists()


def test_claude_receives_blender_tools(monkeypatch, tmp_path):
    sdk = pytest.importorskip('claude_agent_sdk')
    from patient_digital_twin.agent.backends import run_claude
    captured = []
    publish = Mock(side_effect=[AssetValidationError('Invalid mesh'), None])

    async def query(**kwargs):
        captured.append(kwargs)
        yield sdk.ResultMessage(subtype='success', duration_ms=1, duration_api_ms=1,
                                is_error=False, num_turns=1, session_id='test', total_cost_usd=.1)

    monkeypatch.setattr(sdk, 'query', query)
    run_claude('inspect anatomy', tmp_path, {'command': sys.executable, 'args': []}, None, 3, 1., effort='medium',
               publish=publish)
    assert publish.call_count == len(captured) == 2
    assert captured[1]['options'].resume == 'test'
    assert captured[0]['options'].effort == captured[1]['options'].effort == 'medium'
    assert captured[1]['options'].max_turns == 2
    # Reported cost is cumulative for the resumed session, so the cap stays the full budget.
    assert captured[1]['options'].max_budget_usd == 1.
    assert 'Invalid mesh' in captured[1]['prompt']
    options = captured[0]['options']
    assert options.tools == []
    assert 'mcp__blender__execute_blender_code' in options.allowed_tools
    assert options.mcp_servers['blender']['command'] == sys.executable
    assert options.max_turns == 3 and options.max_budget_usd == 1.


def test_claude_budget_is_cumulative_across_repairs(monkeypatch, tmp_path):
    sdk = pytest.importorskip('claude_agent_sdk')
    from patient_digital_twin.agent.backends import run_claude
    captured, costs = [], iter([.6, 1.2])
    publish = Mock(side_effect=AssetValidationError('Invalid mesh'))

    async def query(**kwargs):
        captured.append(kwargs['options'])
        yield sdk.ResultMessage(subtype='success', duration_ms=1, duration_api_ms=1,
                                is_error=False, num_turns=1, session_id='test', total_cost_usd=next(costs))

    monkeypatch.setattr(sdk, 'query', query)
    with pytest.raises(RuntimeError, match='limits exhausted'):
        run_claude('inspect anatomy', tmp_path, {'command': sys.executable, 'args': []}, None, 9, 1.,
                   publish=publish, max_repairs=5)
    # The session total reached the budget after the first repair; no third attempt starts.
    assert [options.max_budget_usd for options in captured] == [1., 1.]


def test_blender_validation_error_survives_mcp_cleanup(tmp_path, monkeypatch):
    mcp = pytest.importorskip('mcp')
    import anyio
    from mcp.client import stdio as mcp_stdio
    from patient_digital_twin.agent import session

    async def initialize():
        pass

    async def execute(*args):
        (tmp_path / 'validation-error.txt').write_text('Invalid mesh')
        return SimpleNamespace(isError=False, content=[])

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield SimpleNamespace(initialize=initialize, call_tool=execute)

    @asynccontextmanager
    async def stdio(*args, **kwargs):
        async with anyio.create_task_group():
            yield None, None

    monkeypatch.setattr(mcp, 'ClientSession', client)
    monkeypatch.setattr(mcp_stdio, 'stdio_client', stdio)
    with pytest.raises(AssetValidationError, match='Invalid mesh'):
        asyncio.run(session.blender_call({'command': sys.executable, 'args': []}, 'export_asset', tmp_path))

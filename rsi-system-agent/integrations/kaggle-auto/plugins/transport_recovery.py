"""Transient transport failure recovery & backoff plugin."""
import json
from pathlib import Path
import time

from rsi_agent.bridge import read_json
from rsi_agent.plugins.plugin_api import ControllerPlugin


def native_session(evidence):
    evidence_dir = Path(evidence)
    for filename, key in [('EXIT.json', 'session_id'), ('NATIVE_SESSION.json', 'actual_session')]:
        path = evidence_dir / filename
        if path.exists():
            value = read_json(path).get(key)
            if value:
                return value
    spec_path = evidence_dir / 'SPEC.json'
    if spec_path.is_file():
        try:
            spec = read_json(spec_path)
        except (OSError, ValueError):
            spec = {}
        workspace = spec.get('workspace')
        if workspace:
            candidate_ids = []
            events_path = evidence_dir / 'events.jsonl'
            if events_path.is_file():
                try:
                    for line in events_path.read_text(encoding='utf-8', errors='ignore').splitlines():
                        if '"session_id"' not in line:
                            continue
                        try:
                            sid = json.loads(line).get('session_id')
                        except ValueError:
                            continue
                        if isinstance(sid, str) and sid:
                            candidate_ids.append(sid)
                            break
                except OSError:
                    pass
            spec_sid = spec.get('session')
            if isinstance(spec_sid, str) and spec_sid and spec_sid not in candidate_ids:
                candidate_ids.append(spec_sid)
            agent_home = Path(workspace) / '.agent-home'
            if agent_home.is_dir():
                for sid in candidate_ids:
                    if any(agent_home.rglob(f'{sid}.jsonl')):
                        return sid
    return None


def classify_interruption(evidence, executor=None):
    """Delegate interruption classification to the matching HarnessPlugin."""
    from rsi_agent.harnesses.base import load_harness
    evidence_dir = Path(evidence)
    if not executor:
        exit_path = evidence_dir / 'EXIT.json'
        if exit_path.exists():
            try:
                executor = read_json(exit_path).get('executor')
            except (OSError, ValueError):
                executor = None
    if executor:
        try:
            return load_harness(executor).classify_interruption(evidence_dir)
        except ValueError:
            pass
    # Fallback when EXIT.json omits executor (e.g., synthetic unit tests): check built-in classifiers.
    from rsi_agent.harnesses.codex import CodexHarness
    from rsi_agent.harnesses.claude import ClaudeHarness
    from rsi_agent.harnesses.thin_loop import ThinLoopHarness
    for cls in (CodexHarness, ClaudeHarness, ThinLoopHarness):
        reason = cls().classify_interruption(evidence_dir)
        if reason is not None:
            return reason
    return None


def native_retry_session(entry, interruption):
    if not interruption:
        return None
    missing_output = interruption == 'structured_output_missing'
    if missing_output and entry.get('structured_output_retry_used'):
        return None
    session = native_session(entry['evidence'])
    if session and missing_output:
        entry['structured_output_retry_used'] = True
    return session


def defer_transport_retry(entry):
    delay = min(60, 2 * entry.get('transport_retry_delay', 1))
    entry['transport_retry_delay'] = delay
    entry['transport_retry_at'] = min(entry['deadline_epoch'], time.time() + delay)
    return entry['transport_retry_at'] < entry['deadline_epoch']


def transport_retry_only(result, requeued):
    """This return kept the same research slot, with no candidate or evaluation to review."""
    return (requeued and result.get('status') == 'failed'
            and result.get('native_interruption') in ('provider_transport', 'subscription_quota')
            and not result.get('candidate') and not result.get('host_evaluation')
            and not result.get('host_evaluation_error'))


class TransportRecoveryPlugin(ControllerPlugin):
    name = 'transport_recovery'

    def prompt_guidance(self, role, controller):
        if role == 'executor':
            return (
                '传输与长度中断续接：传输中断后的续接先检查现有产物与作业回执，继续已有进度。'
                'native_interruption=output_length表示上次回复被单次输出上限截断：先核对已写文件和已有作业，'
                '再以较小工具调用或文件片段继续，避免重复执行未确认的半段命令；收尾时先用脚本把精简RETURN.json'
                '（控制在2KB内）写入return_path，并保持最终回复简短，避免推理加JSON再次触顶；不增加输出上限或申请新的时间窗口。'
            )
        return None

    def classify(self, evidence, executor=None):
        return classify_interruption(evidence, executor=executor)

    def retry_session(self, entry, interruption):
        return native_retry_session(entry, interruption)

    def defer(self, entry):
        return defer_transport_retry(entry)

    def is_retry_only(self, result, requeued):
        return transport_retry_only(result, requeued)

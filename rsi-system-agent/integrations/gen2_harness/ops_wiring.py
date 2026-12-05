"""Trusted Host bindings for Gen2 operations."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
import time

from integrations.gen2_ops._host import identifier, read_object, write_object
from integrations.gen2_ops.asset_catalog import AssetCatalog, DEFAULT_CATALOG
from integrations.gen2_ops.help_bridge import HelpBridge
from integrations.gen2_ops.heterogeneous_critic import HeterogeneousCritic
from integrations.gen2_ops.isolated_env import IsolatedEnv
from integrations.gen2_ops.live_quota_and_submit import AccountAuthority, LiveQuotaView, SubmissionGate
from integrations.gen2_ops.usage_accounting import UsageSource, reconcile_cost, write_backfill

from .budget import native_limit
from .contracts import stored_path, verify_delivery
from .gates import require
from .hooks import record_submission, submission_identity
from .host_ops_tools import OPS_FIELDS


@dataclass(frozen=True)
class LiveOps:
    competition: str
    account: str
    authority: AccountAuthority
    target_path: Path
    quota_path: Path
    mid_ledger_path: Path | None = None
    critic_config: Path | None = None
    research_family: str = ''
    install_index: str | None = None
    reserve_final: int = 1


@dataclass(frozen=True)
class OpsConfig:
    task_id: str = 'gen2'
    round_id: str = 'round-1'
    mode: str | None = None
    catalog: Path = DEFAULT_CATALOG
    wheelhouse: Path | None = None
    allowed_wheels: tuple[str, ...] = ()
    allowed_sdists: tuple[str, ...] = ()
    live: LiveOps | None = None
    cost_path: Path | None = None
    relay_path: Path | None = None
    online_tools: tuple[str, ...] = ()


class OpsWiring:
    def __init__(self, host, config):
        self.host = host
        mode = config.mode if config.mode is not None else ('replay' if host.deadline.replay else 'live')
        require(mode in ('live', 'blind', 'replay') and (mode != 'live' or not host.deadline.replay)
                and (mode == 'live' or config.live is None), 'operations mode differs from the Host deadline or policy')
        self.config = replace(config, mode=mode)
        require(set(config.online_tools) <= OPS_FIELDS.keys() and
                (mode == 'live' or not {'search_assets', 'submit_candidate'} & set(config.online_tools)),
                'operation tools differ from the Host mode')
        self.online_tools = tuple(OPS_FIELDS) if mode == 'live' else config.online_tools
        identifier(f'help-{identifier(config.task_id)}-1')
        identifier(config.round_id)
        self.help = HelpBridge(host.root)
        self.catalog = AssetCatalog(config.catalog, blind_mode=mode != 'live')
        live = config.live
        env_root = host.env_root or host.root.with_name(host.root.name + '.env')
        self.env = IsolatedEnv(env_root, mode=mode, wheelhouse=config.wheelhouse,
                               allowed_wheels=config.allowed_wheels, allowed_sdists=config.allowed_sdists,
                               index_url=live.install_index if live else None, base_venv=host.launch_config.python_env)
        self.critic = self.quota = self.gate = None
        protected = [config.cost_path, config.relay_path, config.wheelhouse]
        if mode != 'live':
            protected.extend((DEFAULT_CATALOG, config.catalog))
        if live:
            require(type(live.reserve_final) is int and live.reserve_final >= 1, 'reserve at least one final slot')
            self.quota = LiveQuotaView(competition=live.competition, account=live.account,
                                       authority=live.authority, target_path=live.target_path,
                                       quota_path=live.quota_path, mid_ledger_path=live.mid_ledger_path)
            self.gate = SubmissionGate(competition=live.competition, account=live.account,
                                       authority=live.authority, control_root=host.root / 'control',
                                       delivery_root=host.root / 'promoted')
            if live.critic_config is not None:
                require(bool(live.research_family.strip()), 'live critic requires the research model family')
                self.critic = HeterogeneousCritic(mode=mode, config_path=live.critic_config,
                                                  state_dir=host.root / 'control/critic')
            protected.extend((live.target_path, live.quota_path, live.mid_ledger_path, live.critic_config))
        self.protected = tuple(Path(path).resolve() for path in protected if path is not None)

    @property
    def invocation(self):
        return len(self.host.ledger.of('tool')) + 1

    def request_help(self, *, reason, unblock_steps='', line_id=None, evidence_refs=None):
        self.host._research_budget()
        return self.help.request_help(task_id=self.config.task_id, invocation=self.invocation, reason=reason,
                                      unblock_steps=unblock_steps, line_id=line_id, evidence_refs=evidence_refs)

    def prepare_prompt(self, prompt):
        state = self.help.current_unblock(task_id=self.config.task_id)
        if state is None:
            return prompt, None
        if not state['can_resume']:
            raise PermissionError(f"Task is blocked by Host help request {state['request_id']}")
        hint = state['resume_hint']
        return (f'{prompt}\n\nHost unblock: {hint}' if hint else prompt), state['request_id']

    def search_assets(self, **filters):
        return self.catalog.search(**filters)

    def read_quota(self):
        if self.quota is None:
            raise PermissionError('Live quota view requires a Host-bound account')
        return self.quota.read(now=self.host.clock())

    @contextmanager
    def _research_operation(self, name, *, deadline_managed=False):
        limit = self.host._research_budget()
        started = time.monotonic()
        try:
            with (nullcontext() if deadline_managed else native_limit(limit)):
                yield limit
        finally:
            self.host.ledger.log('ops', operation=name, seconds=time.monotonic() - started)
            self.host._fallback()

    @property
    def install_online(self):
        return bool(self.config.live and self.config.live.install_index)

    def freeze_env(self, requirements=(), *, network=False, timeout=None):
        with self._research_operation('python_env', deadline_managed=True) as remaining:
            limit = remaining if timeout is None else min(timeout, remaining)
            receipt = self.env.freeze(self.config.task_id, requirements, network=network, timeout=limit)
            if self.host.run_state:
                specs = [f'{name}=={pin}' if pin else name for name, pin in receipt['install']['requirements'].items()]
                self.host.run_state.update(requested_packages=specs, packages_network=network)
            return receipt

    def restore_env(self):
        state = self.host.run_state.data
        if state['requested_packages'] and self.python_env is None:
            self.freeze_env(state['requested_packages'], network=state['packages_network'])

    @property
    def python_env(self):
        receipt = self.env.current(self.config.task_id)
        return Path(receipt['python']).parents[1] if receipt else None

    def sandbox(self, config):
        return replace(config, python_env=self.python_env or config.python_env, ops_tools=self.online_tools,
                       forbidden=(*config.forbidden, *self.protected))

    def review(self, context, *, stalled_rounds, direction_split=False):
        if self.critic is None:
            raise PermissionError('Heterogeneous review requires a live Host credential binding')
        with self._research_operation('critic'):
            return self.critic.review(round_id=self.config.round_id, source_family=self.config.live.research_family,
                                      context=context, stalled_rounds=stalled_rounds, direction_split=direction_split)

    def _delivery(self, candidate_id, kind, *, new=False):
        if self.gate is None:
            raise PermissionError('Submission requires a live Host platform account')
        if kind == 'mid':
            if new:
                self._submission_window(kind)
            record = self.host.records.get(candidate_id)
            require(record and any(self.host._eligible(record, ruler) for ruler in ('target', 'proxy')),
                    'MID requires qualifying development evidence and the configured probe')
            self.host.lock.verify()
            self.host._promote(candidate_id)
            return self.host.promotions[candidate_id]['identity']
        if new:
            self._submission_window(kind)
        return submission_identity(self.host.ledger, candidate_id, kind)

    def _submission_window(self, kind):
        phase = self.host.deadline.final_phase(self.host.clock())
        if kind == 'mid':
            require(phase != 'expired', 'competition has ended')
            self.host._research_budget()
        else:
            require(kind == 'final' and phase == 'sealed', 'final submission requires the competition freeze window')

    def stage_submission(self, candidate_id, *, submission_kind='final'):
        pending = any(row['candidate_id'] == candidate_id and row.get('submission_kind', 'final') == submission_kind
                      for row in self.host.ledger.of('send'))
        identity = self._delivery(candidate_id, submission_kind, new=not pending)
        verify_delivery(stored_path(self.host.root, candidate_id, identity), identity)
        return self.gate.request_submission(candidate_id, submission_kind=submission_kind)

    def submit(self, candidate_id, platform, *, submission_kind='final', targets=None):
        prior = any(row['candidate_id'] == candidate_id and row.get('submission_kind', 'final') == submission_kind
                    for row in self.host.ledger.of('send'))
        identity = self._delivery(candidate_id, submission_kind, new=not prior)
        reserve = self.config.live.reserve_final

        def check_quota(request):
            quota = self.quota.read(now=self.host.clock(), account=request['account'])['quota']
            if quota['status'] != 'current' or quota['remaining_today'] <= reserve:
                raise PermissionError('MID quota unavailable or final reservation would be consumed')

        def send(_staged, _identity, send_id):
            return self.gate.consume_staged_request(candidate_id, platform=platform, targets=targets, send_id=send_id,
                                                    submission_kind=submission_kind, reserve_final=reserve,
                                                    check_quota=check_quota if submission_kind == 'mid' else None,
                                                    on_verified=self._bind_upload,
                                                    before_action=lambda: self._submission_window(submission_kind))

        return record_submission(self.host.ledger, candidate_id, send,
                                 submission_kind=submission_kind, identity=identity)

    def release_upload(self, candidate_id, platform, *, submission_kind='final', targets=None):
        prior = next((row for row in self.host.ledger.of('send') if row['candidate_id'] == candidate_id
                      and row.get('submission_kind', 'final') == submission_kind), None)
        require(self.gate and prior, 'No bound upload to release')
        return self.gate.consume_staged_request(candidate_id, platform=platform, targets=targets,
                                                submission_kind=submission_kind, send_id=prior['send_id'],
                                                check_quota=lambda _: None, release_if_absent=True)

    def _bind_upload(self, request):
        ledger = self.host.ledger
        send_id = request['send_id']
        binding = {key: request[key] for key in ('account', 'account_role', 'credential_ref', 'artifact_sha256')}
        binding['targets'] = {kind: target.get('ref') for kind, target in request['targets'].items()}
        prior = next((row for row in reversed(ledger.of('upload')) if row['send_id'] == send_id), None)
        if prior is None or prior['binding'] != binding:
            ledger.log('upload', candidate_id=request['candidate_id'], send_id=send_id, binding=binding)

    def usage_owner(self):
        return f'{self.config.task_id}.{self.invocation}'

    def finish_round(self):
        sources = {}
        turns = self.host.ledger.of('tool')
        for row in turns:
            engine, state = row.get('engine'), row.get('private_state')
            if engine in ('pi', 'codex') and state:
                workspace = Path(state) / 'state' / engine
                owner = row['usage_owner']
                sources.setdefault(workspace, UsageSource(owner, workspace, engine,
                                                          gateway_metered=row['auth_mode'] == 'gateway' or
                                                          self.config.relay_path is not None,
                                                          ledger_owners=(owner,)))
        target = self.host.root / 'COST.json'
        error = self.host.root / 'COST_ERROR.json'
        relay = dict(relay_path=self.config.relay_path, relay_turns=turns)
        try:
            if self.config.cost_path is not None:
                report = write_backfill(self.config.cost_path, target, list(sources.values()), **relay)
            else:
                original = read_object(target, 'COST ledger') if target.is_file() else {'schema_version': 1, 'requests': []}
                report = reconcile_cost(original, list(sources.values()), **relay)
                write_object(target, report)
            error.unlink(missing_ok=True)
            return report
        except (OSError, ValueError) as exc:
            write_object(error, {'status': 'accounting_failed', 'error': type(exc).__name__})
            return None

"""The online rules of ``plurai ci run`` and ``plurai ci validate --online``: the committed commits exist, the scenario and eval commits
were checked as a pair (checking them when no result is stored), the corpus ids exist, the org has credit, and every smoke name is in the
committed scenario set.

Each rule that stops the run raises :class:`StopRun` carrying the :class:`~plurai.report.Stopped` that earns its heading and exit
code. The errors of the backend pass through for the caller to map: :class:`~plurai.ci.backend.TokenRejected`, ``TokenRefused``
and ``UpgradeRefused`` (a 401, a 403 and a 426, never retried) and ``BackendUnreachable`` (no answer after the retries).
:func:`stop_for` is the one map from the first two and the last to a stop; a 426 carries a typed refusal each caller reports in
its own way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from plurai.artifact_address import commit_label
from plurai.ci.backend import AddressRefused, Artifact, Backend, BackendUnreachable, CommitRefused, TokenRefused, TokenRejected
from plurai.ci.config import SuiteAddress
from plurai.report import Stopped
from plurai.report.run import TIERS

#: What the customer can do when the backend ran the pair check and stored no result: the backend has to be looked at.
_PAIR_FIX = (
    'run it again; if the backend keeps returning no result, ask for the check with `get_pair_check` and `run` true and report what it answers. '
    'Nothing is committed either way, so the manifest stays as it is.'
)


class StopRun(Exception):  # noqa: N818 - a stop is a result, not an error condition
    """A step ended the run; ``stopped`` is its heading, fix and exit code."""

    def __init__(self, stopped: Stopped) -> None:
        super().__init__(stopped.reason)
        self.stopped = stopped


def stop_for(error: TokenRejected | TokenRefused | BackendUnreachable, *, repo: str | None = None) -> Stopped:
    """The stop a backend error ends a command with. ``repo`` names the repository in the fix of a rejected token."""
    if isinstance(error, TokenRejected):
        return Stopped.token_rejected(repo)
    if isinstance(error, TokenRefused):
        return Stopped.token_refused(error.route)
    return Stopped.not_measured('infra', 'the backend did not answer', 'run it again once the backend answers.', detail=str(error))


@dataclass(frozen=True)
class Suite:
    """The three commits and the corpora as the backend reads them."""

    scenarios: Artifact
    evals: Artifact
    env: Artifact
    corpus: tuple[Artifact, ...]
    #: What the checks found that does not stop the run, for the report's notes: findings of the pair check, and a read that failed.
    notes: tuple[str, ...] = ()

    @property
    def artifacts(self) -> tuple[Artifact, ...]:
        return (self.scenarios, self.evals, self.env, *self.corpus)

    @property
    def scenario_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.scenarios.scenarios)

    @property
    def policies(self) -> tuple[tuple[str, str], ...]:
        """The policies of the eval set with their tiers; :func:`check_suite` has refused a read that has none or cannot place one."""
        return self.evals.policy_tiers or ()

    def digests(self) -> dict[str, str]:
        """Each corpus id's pinned digest, for the corpora that carry one. A commit is its own identity and has no digest."""
        return {a.id: a.pinned_digest for a in self.corpus if a.pinned_digest}

    def drifted(self) -> tuple[str, ...]:
        return tuple(a.id for a in self.corpus if a.pinned_digest_drift)


def _require_commit(backend: Backend, kind: str, address: SuiteAddress, artifact_kind: str, sha: str) -> Artifact:
    try:
        artifact = backend.commit_artifact(address.workspace_id, artifact_kind, sha)
    except AddressRefused as refused:
        raise StopRun(Stopped.address_refused(kind, address.workspace_id, sha)) from refused
    if artifact is None:
        raise StopRun(Stopped.not_on_backend(kind, commit_label(address.workspace_id, sha)))
    return artifact


def _require_corpus(backend: Backend, corpus_id: str) -> Artifact:
    artifact = backend.artifact(corpus_id)
    if artifact is None:
        raise StopRun(Stopped.not_on_backend('corpus', corpus_id))
    if artifact.status != 'done':
        raise StopRun(
            Stopped.suite_unavailable(
                'the committed corpus is not published', f'the committed corpus {corpus_id} is not published (status `{artifact.status}`)'
            )
        )
    return artifact


def _pair_notes(address: SuiteAddress, backend: Backend) -> tuple[str, ...]:
    """The findings of the pair check, as notes. A pair no operation checked is checked here, so a run never stops only because the
    check is missing. Raises :class:`StopRun` for a check the backend refuses or runs without storing a result."""
    try:
        pair = backend.pair_check(address.workspace_id, address.scenario_sha, address.eval_sha)
        if not pair.checked:
            pair = backend.pair_check(address.workspace_id, address.scenario_sha, address.eval_sha, run=True)
    except CommitRefused as refused:
        raise StopRun(Stopped.suite_unavailable('the scenario and eval commits could not be checked as a pair', str(refused))) from refused
    if not pair.checked:
        raise StopRun(
            Stopped.suite_unavailable(
                'the check of the scenario and eval commits as a pair returned no result',
                f'the scenarios {address.scenario_sha[:12]} and the evals {address.eval_sha[:12]} of workspace {address.workspace_id} have no pair check '
                'after the backend ran it',
                fix=_PAIR_FIX,
            )
        )
    return pair.notes


def _marks(address: SuiteAddress, backend: Backend, scenarios: Artifact) -> tuple[Artifact, tuple[str, ...]]:
    """``scenarios`` with the solvability marks the pair carries, and a note when they could not be read. A read of a commit says
    every scenario is untested until it names the eval commit that grades it."""
    try:
        marked = backend.scenario_marks(address.workspace_id, address.scenario_sha, address.eval_sha)
    except (CommitRefused, BackendUnreachable) as error:
        return scenarios, (f'the solvability marks of the pair could not be read ({error}); no scenario is skipped as unsolvable here',)
    return replace(scenarios, scenarios=marked.scenarios or scenarios.scenarios), ()


def check_suite(backend: Backend, address: SuiteAddress) -> Suite:
    """Every committed commit exists, its content can be read, the scenario and eval commits were checked as a pair, and every corpus
    id exists and is published.

    Raises :class:`StopRun` (not measured: suite, naming the commit or the id) otherwise.
    """
    scenarios = _require_commit(backend, 'scenario set', address, 'scenarios', address.scenario_sha)
    evals = _require_commit(backend, 'eval set', address, 'evals', address.eval_sha)
    env = _require_commit(backend, 'env', address, 'env', address.env_sha)
    corpus = tuple(_require_corpus(backend, corpus_id) for corpus_id in address.corpus)
    if not evals.policy_tiers:
        raise StopRun(
            Stopped.suite_unavailable(
                'the policies of the committed eval set cannot be loaded',
                f'the policies of the committed eval set {address.eval_sha[:12]} of workspace {address.workspace_id} cannot be loaded on the backend',
            )
        )
    unknown = sorted({tier for _, tier in evals.policy_tiers if tier not in TIERS})
    if unknown:
        raise StopRun(
            Stopped.suite_unavailable(
                'the committed eval set has a policy tier this SDK does not know',
                f'the committed eval set {address.eval_sha[:12]} names the tier {", ".join(unknown)}; this SDK knows {", ".join(TIERS)}',
                fix='update the SDK; a policy with a tier it cannot place would not count toward the check.',
            )
        )
    if not scenarios.scenarios:
        raise StopRun(
            Stopped.suite_unavailable(
                'the committed scenario set lists no scenarios',
                f'the committed scenario set {address.scenario_sha[:12]} of workspace {address.workspace_id} lists no scenarios',
            )
        )
    notes = _pair_notes(address, backend)
    scenarios, mark_notes = _marks(address, backend, scenarios)
    return Suite(scenarios, evals, env, corpus, (*notes, *mark_notes))


def check_credits(backend: Backend) -> str | None:
    """Stops when the org's credit state is not ``ok``. Returns the state it saw, or ``None`` when the backend exposes none (the
    first thread-route 402 is then the signal)."""
    state = backend.credits()
    if state is None:
        return None
    if state.state != 'ok':
        raise StopRun(Stopped.gateway_402(state.state, state.resets_at))
    return state.state


def check_smoke_names(suite: Suite, smoke: Sequence[str]) -> None:
    """Refuses (65) a smoke name the committed scenario set does not have, naming it."""
    known = set(suite.scenario_names)
    missing = [name for name in smoke if name not in known]
    if missing:
        raise StopRun(
            Stopped.refused(
                'ci.yaml smoke names a scenario the suite does not have',
                f'ci.yaml `smoke` names {", ".join(f"`{name}`" for name in missing)}, which the committed scenario set does not have; remove or rename it',
            )
        )

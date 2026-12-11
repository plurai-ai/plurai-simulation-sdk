"""The address of the artifacts a run uses: a workspace id and one commit sha per kind.

A saved workspace names its three artifacts by commit. The workspace's manifest
(``plurai.env.yaml``, beside ``simulate.py``) holds the address under these keys, and nothing else in the SDK spells them
differently:

* ``workspace_id``: the workspace whose repositories hold the commits;
* ``scenario_sha``: the commit of the workspace's scenario set;
* ``eval_sha``: the commit of its eval set;
* ``env_sha``: the commit of its mock environment.

The run command reads the manifest by default and takes the same four values as flags (``--workspace-id``,
``--scenario-sha``, ``--eval-sha``, ``--env-sha``). A flag beats the manifest, so a recorded command line re-runs the commits
it names however the manifest has moved since. A run needs a scenario commit; the eval commit and the env commit are optional (a run
with no eval commit is unscored).

Stdlib and PyYAML only.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final
from urllib.parse import quote

import yaml

#: The manifest file a saved workspace commits beside its ``simulate.py``.
MANIFEST_FILENAME: Final = 'plurai.env.yaml'

WORKSPACE_KEY: Final = 'workspace_id'
SCENARIO_KEY: Final = 'scenario_sha'
EVAL_KEY: Final = 'eval_sha'
ENV_KEY: Final = 'env_sha'

#: Every key of the address, in the order it is printed and recorded. The manifest, the command-line flags, the backend's
#: ``POST /threads`` body, a finalize result and a transcript's ``metadata`` all spell the four fields exactly so.
ADDRESS_KEYS: Final = (WORKSPACE_KEY, SCENARIO_KEY, EVAL_KEY, ENV_KEY)

#: A commit sha as the mock address and the commit reads spell it: the full 40 lowercase hex digits.
SHA_PATTERN: Final = re.compile(r'[0-9a-f]{40}')

#: The largest manifest read. A manifest holds a few dozen short entries; the bound keeps a stray huge file from being slurped.
_MANIFEST_READ_LIMIT: Final = 1_048_576


def commit_label(workspace_id: str, sha: str) -> str:
    """The name of one commit of a workspace in messages, dataset names and run names: ``<workspace>@<sha>``."""
    return f'{workspace_id}@{sha}'


def commit_path(workspace_id: str, kind: str, sha: str, *rest: str) -> str:
    """The server-relative path of one commit of a workspace's artifact, with ``rest`` appended as further segments."""
    base = f'/workspaces/{quote(workspace_id, safe="")}/{quote(kind, safe="")}/{quote(sha, safe="")}'
    return '/'.join([base, *(quote(part, safe='') for part in rest)])


def mock_route(workspace_id: str, env_sha: str) -> str:
    """The server-relative address of the mock that runs commit ``env_sha`` of the workspace's env, with its trailing slash."""
    return f'/mock/{workspace_id}/{env_sha}/'


def commit_mock_url(base_url: str, workspace_id: str, env_sha: str) -> str:
    """The address of the mock of one env commit behind the backend at ``base_url``. A request to ``<address>health`` starts it."""
    return f'{base_url.rstrip("/")}{mock_route(workspace_id, env_sha)}'


def flag_of(key: str) -> str:
    """The command-line flag of an address key: ``scenario_sha`` is ``--scenario-sha``."""
    return '--' + key.replace('_', '-')


def address_of(values: Mapping[str, object]) -> dict[str, str]:
    """The address keys ``values`` holds as a non-empty string, under their wire names and in address order.

    The one reading of an address out of a recorded document (a ``run_summary.json``'s ``address``, a finalize result's fields).
    """
    return {key: value for key in ADDRESS_KEYS if isinstance(value := values.get(key), str) and value}


class AddressError(ValueError):
    """The address a run was given cannot be used; the message says what to change."""


@dataclass(frozen=True, slots=True)
class RunAddress:
    """A workspace and the commit of each artifact kind the run uses. A kind with no commit is not used."""

    workspace_id: str
    scenario_sha: str
    eval_sha: str | None = None
    env_sha: str | None = None
    #: The keys that came from the manifest rather than a flag. Not part of the identity of the address.
    from_manifest: frozenset[str] = field(default=frozenset(), compare=False)

    @property
    def scenario_label(self) -> str:
        """A name for the scenario commit: a dataset name, a run name, a message."""
        return commit_label(self.workspace_id, self.scenario_sha)

    @property
    def eval_label(self) -> str:
        """A name for the eval commit in messages. Raises when the run names none."""
        return commit_label(self.workspace_id, self.require_eval_sha())

    def require_eval_sha(self) -> str:
        """The eval commit; a run without one is not scored, and a caller that scores it has no commit to read."""
        if not self.eval_sha:
            raise RuntimeError('the run names no eval commit')
        return self.eval_sha

    def mock_url(self, base_url: str) -> str | None:
        """The address of the mock of this address's env commit behind the backend at ``base_url``; ``None`` when no env commit is named."""
        return commit_mock_url(base_url, self.workspace_id, self.env_sha) if self.env_sha else None

    def present(self) -> dict[str, str]:
        """The fields that hold a value, under their wire names."""
        return address_of({key: getattr(self, key) for key in ADDRESS_KEYS})

    def flags(self) -> list[str]:
        """The command-line flags that name this address, so a recorded command re-runs the same commits."""
        return [part for key, value in self.present().items() for part in (flag_of(key), value)]


def read_manifest_address(directory: Path) -> dict[str, str]:
    """The address keys the manifest in ``directory`` holds, or ``{}`` when there is no manifest or it names none.

    A manifest that is there and cannot be read is refused: running on the default address in its place would run other
    commits than the ones the workspace names.
    """
    path = directory / MANIFEST_FILENAME
    if not path.is_file():
        return {}
    try:
        with path.open(encoding='utf-8') as handle:
            text = handle.read(_MANIFEST_READ_LIMIT)
    except (OSError, ValueError) as error:
        raise AddressError(f'{path} cannot be read ({type(error).__name__}); restore it from git, or name the commits with flags') from error
    return parse_manifest_address(text, str(path))


def parse_manifest_address(text: str, source: str) -> dict[str, str]:
    """The address keys of manifest ``text`` (read from ``source``, a name for messages), or ``{}`` when it names none.

    The one parse of a manifest, for the file in the working tree and for the same file at a git commit.
    """
    try:
        manifest = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise AddressError(f'{source} cannot be read ({type(error).__name__}); restore it from git, or name the commits with flags') from error
    if manifest is None:
        return {}
    if not isinstance(manifest, Mapping):
        raise AddressError(f'{source} is not a mapping of keys to values; restore it from git')
    held: dict[str, str] = {}
    for key in ADDRESS_KEYS:
        value = manifest.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise AddressError(f'`{key}` in {source} is not a string (it holds {value!r}); quote the value in the manifest, or restore the manifest from git')
        if value.strip():
            held[key] = value.strip()
    return held


def resolve_run_address(
    *,
    workdir: Path | None,
    workspace_id: str | None = None,
    scenario_sha: str | None = None,
    eval_sha: str | None = None,
    env_sha: str | None = None,
) -> RunAddress:
    """The address a run uses, from its flags first and the manifest in ``workdir`` for what the flags leave out.

    Raises :class:`AddressError` when no scenario commit is named, when a commit has no workspace to read it from, or when the
    manifest is unusable.
    """
    flags = {WORKSPACE_KEY: workspace_id, SCENARIO_KEY: scenario_sha, EVAL_KEY: eval_sha, ENV_KEY: env_sha}
    flags = {key: stripped for key, value in flags.items() if value is not None and (stripped := value.strip())}
    manifest = read_manifest_address(workdir) if workdir is not None else {}
    values: dict[str, str] = dict(flags)
    taken: set[str] = set()
    for key in ADDRESS_KEYS:
        if key in values or key not in manifest:
            continue
        values[key] = manifest[key]
        taken.add(key)
    if SCENARIO_KEY not in values:
        raise AddressError(
            'name the scenario set: pass a commit with --scenario-sha, or add `scenario_sha` to the workspace manifest '
            f'({MANIFEST_FILENAME}) beside simulate.py'
        )
    workspace = values.get(WORKSPACE_KEY)
    if workspace is None:
        raise AddressError(
            'a commit is named but the workspace is not: pass --workspace-id, or add `workspace_id` to the workspace manifest '
            f'({MANIFEST_FILENAME}) that holds the commits'
        )
    return RunAddress(
        workspace_id=workspace,
        scenario_sha=values[SCENARIO_KEY],
        eval_sha=values.get(EVAL_KEY),
        env_sha=values.get(ENV_KEY),
        from_manifest=frozenset(taken),
    )

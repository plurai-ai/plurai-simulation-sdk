"""Waiting for the env's mock before the first thread opens.

The mock of one env commit lives at ``<base>/mock/<workspace_id>/<env_sha>/``, an address the client builds from its manifest. A
request to ``<address>health`` starts the mock when none runs, and the box answers 503 while it comes up: the wait polls until the mock
answers 2xx. The answers a request cannot fix stop the run, as they stop a scenario's own mock calls (the cause is
:func:`~plurai._mocking.resolution.mock_route_cause`): a 410 (the workspace's env holds no such commit), 400 ``mock_address_refused`` (the
workspace name is not a plain name), 409 ``mock_smoke_failed`` (the commit fails the env contract check on this backend build) and 502
``mock_start_failed`` (the mock did not start). Any other answer that is not 2xx, and a transport
error, is not a ready mock: the wait backs off and tries again until its bound, and the stop names the last one. A 503 with no code is a
sandbox that has never started.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Final

import httpx

from plurai.artifact_address import commit_label, mock_route
from plurai.ci.backend import Backend, code_of, refuse
from plurai.ci.online import StopRun
from plurai.report import Stopped
from plurai.report.run import CAUSES

#: The whole wait, and the polling interval it starts at and backs off to.
BOUND_SECONDS: Final = 300.0
INTERVAL_SECONDS: Final = 3.0
MAX_INTERVAL_SECONDS: Final = 30.0

#: The detail of the stop for each proxy refusal that ends the wait, keyed by the refusal's route cause. The cause itself is
#: :func:`~plurai._mocking.resolution.mock_route_cause` of the answer, the vocabulary a scenario's own mock calls are classified by.
_REFUSAL_DETAIL: Final = {
    'address_refused': 'the box refused the mock address of {which}: {message}',
    'smoke_failed': 'the box refused to start the mock of {which}: {message}',
    'start_failed': 'the mock of {which} did not start: {message}',
}


def _stop_for(response: httpx.Response, workspace_id: str, env_sha: str) -> Stopped | None:
    """The stop an answer is, or ``None`` for an answer that is waited out."""
    # The resolver loads the mock runtime; it is read here so that importing the CI commands stays light.
    from plurai._mocking.resolution import mock_route_cause  # noqa: PLC0415

    which = commit_label(workspace_id, env_sha)
    cause = mock_route_cause(status_code=response.status_code, code=code_of(response), transport=None)
    if cause == 'not_deployed':
        return Stopped.not_on_backend('env', which)
    if cause in _REFUSAL_DETAIL:
        known = CAUSES[cause]
        detail = _REFUSAL_DETAIL[cause].format(which=which, message=_message(response))
        return Stopped.not_measured(known.cls, known.words, f'{known.next_step}.', detail=detail)
    return None


def _message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return 'no message'
    message = body.get('error') if isinstance(body, dict) else None
    return message if isinstance(message, str) and message else 'no message'


def wait_for_mock(
    backend: Backend,
    workspace_id: str,
    env_sha: str,
    *,
    bound: float = BOUND_SECONDS,
    interval: float = INTERVAL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Returns when the mock of the env commit answers. Raises :class:`StopRun` for an answer a request cannot fix or when ``bound``
    seconds pass, and the refusal of :func:`~plurai.ci.backend.refuse` for a 401, 403 or 426."""
    route = f'{mock_route(workspace_id, env_sha)}health'
    deadline = clock() + bound
    wait = interval
    last = 'no answer'
    while True:
        try:
            response: httpx.Response | None = backend.client.get(route)
        except httpx.HTTPError as failure:
            response = None
            last = type(failure).__name__
        if response is not None:
            status = response.status_code
            refuse(response, route)
            if (stopped := _stop_for(response, workspace_id, env_sha)) is not None:
                raise StopRun(stopped)
            if 200 <= status < 300:
                return
            last = f'HTTP {status}'
            # An answer that is not 2xx and carries no code is a sandbox that has never started, a proxy in front of one that
            # is starting, or a route that is not the mock's: back off instead of hammering it.
            wait = min(MAX_INTERVAL_SECONDS, wait * 2) if code_of(response) is None else interval
        remaining = deadline - clock()
        if remaining <= 0:
            unavailable = CAUSES['unavailable']
            raise StopRun(
                Stopped.not_measured(
                    unavailable.cls,
                    'the mock did not answer in time',
                    f'{unavailable.next_step}.',
                    detail=f'the last answer from {route} was {last}',
                )
            )
        sleep(min(wait, remaining))

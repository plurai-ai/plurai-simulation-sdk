"""The shared reading of an eval commit's ``policies.yaml`` answer: the state headers that ride beside it and the policies it holds.

``GET /workspaces/{W}/evals/{S}/policies.yaml`` answers the file and two headers that say whether the bytes are a committed set or an
open edit session's working copy. The ``plurai fetch policies`` command and the run's pre-flight read the same answer over
different transports; both take the headers, the YAML parse and the policies mapping from here.

Stdlib, httpx and PyYAML only.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import httpx
import yaml

#: The policies-state response header and the edit-session header that names the open session beside a ``draft`` state.
STATE_HEADER: Final = 'X-Plurai-Policies-State'
SESSION_HEADER: Final = 'X-Plurai-Edit-Session'
#: The states the backend documents on the route.
STATES: Final = ('promoted', 'draft', 'unknown')

#: The libyaml loader when PyYAML was built with it, else the pure-Python one. Both build the same plain values.
_SAFE_LOADER: Final = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)


def header_value(response: httpx.Response, name: str) -> str | None:
    """The last value of a header, trimmed, or ``None`` when it is absent or empty; names match case-insensitively, as proxies re-case them."""
    values = response.headers.get_list(name)
    return values[-1].strip() or None if values else None


def parse_yaml(text: str) -> Any:  # noqa: ANN401 - whatever the file holds
    """The value of YAML ``text``. Raises :class:`yaml.YAMLError` for text that is not YAML."""
    return yaml.load(text, Loader=_SAFE_LOADER)  # noqa: S506 - the loader is the safe one


def policy_bodies(document: object) -> Mapping[Any, Any] | None:
    """The policies of a parsed ``policies_config.yaml`` (policy name to body), or ``None`` when the file is not a mapping.

    The file is a flat mapping with a policy name at each top-level key and no wrapper key, exactly as the backend writes it and serves it
    verbatim; a policy may itself be named ``policies``. An empty mapping is a known-empty set and returns ``{}``; a null, list or scalar
    document is not a policies file.
    """
    return document if isinstance(document, Mapping) else None

"""Vercel Sandbox backend (Active CPU billing + confirmed terminal teardown).

Talks to the Vercel Sandboxes REST API using the Python standard library only.
Supports credentials via ``VERCEL_TOKEN`` or a strict ``0600`` token file at
``VERCEL_TOKEN_FILE`` (defaulting to ``~/.config/compute-offload/vercel-token``).
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shlex
import stat
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from bespokelabs.sandbox.exceptions import (
    FeatureNotSupportedError,
    SandboxAuthenticationError,
    SandboxConfigurationError,
    SandboxConnectionError,
    SandboxCreationError,
    SandboxError,
    SandboxExecutionError,
    SandboxNotFoundError,
    SandboxTimeoutError,
)
from bespokelabs.sandbox.types import (
    BackendCapabilities,
    FileInfo,
    NetworkPolicy,
    SandboxConfig,
    SandboxListing,
    SandboxResult,
    SandboxSessionState,
    SnapshotInfo,
    SnapshotKind,
)

_BACKEND = "vercel"
_DEFAULT_API_URL = "https://api.vercel.com/v1/sandboxes"
_TERMINAL_STATES = frozenset({"stopped", "terminated", "deleted", "exited"})

TransportFn = Callable[[str, str, dict[str, str], Any, float], tuple[int, bytes]]


def _load_secret_token(env_var: str, file_env_var: str, default_rel_path: str) -> str:
    direct = os.environ.get(env_var, "").strip()
    if direct:
        return direct
    file_path_str = os.environ.get(file_env_var, "").strip()
    path = Path(file_path_str) if file_path_str else (Path.home() / default_rel_path)
    if not path.exists() or path.is_symlink() or not path.is_file():
        raise SandboxAuthenticationError(
            f"Missing {env_var} or 0600 token file at {path}",
            backend=_BACKEND,
            op="auth",
        )
    st = path.stat()
    if stat.S_IMODE(st.st_mode) != 0o600:
        raise SandboxAuthenticationError(
            f"Token file {path.name} must have mode 0600",
            backend=_BACKEND,
            op="auth",
        )
    tok = path.read_text(encoding="utf-8").strip()
    if not tok:
        raise SandboxAuthenticationError(
            f"Token file {path.name} is empty",
            backend=_BACKEND,
            op="auth",
        )
    return tok


def _default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: Any,
    timeout: float,
) -> tuple[int, bytes]:
    data = None
    req_headers = {"Accept": "application/json", **headers}
    if payload is not None:
        if isinstance(payload, (bytes, bytearray)):
            data = bytes(payload)
            req_headers.setdefault("Content-Type", "application/octet-stream")
        else:
            data = json.dumps(payload).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _network_to_payload(policy: NetworkPolicy | None, allow_internet: bool) -> dict[str, Any]:
    if policy is None:
        return {"egress": "all" if allow_internet else "none"}
    if policy.mode == "public":
        return {"egress": "all"}
    if policy.mode == "none":
        return {"egress": "none"}
    if policy.cidrs:
        raise FeatureNotSupportedError(
            "Vercel Sandbox egress allowlists accept domain hostnames, not CIDR ranges",
            backend=_BACKEND,
            op="network",
        )
    return {"egress": "allowlist", "allowlist": list(policy.domains)}


class VercelSession:
    """Live Vercel Sandbox session billed on Active CPU only."""

    def __init__(
        self,
        *,
        sandbox_id: str,
        api_url: str,
        token_loader: Callable[[], str],
        transport: TransportFn,
        config_meta: dict[str, Any],
        teardown_confirm_polls: int = 10,
        teardown_poll_interval_secs: float = 0.2,
    ) -> None:
        self._id = sandbox_id
        self._api_url = api_url.rstrip("/")
        self._token_loader = token_loader
        self._transport = transport
        self._config_meta = config_meta
        self._teardown_polls = max(1, teardown_confirm_polls)
        self._teardown_interval = max(0.0, teardown_poll_interval_secs)

    @property
    def provider_resource_id(self) -> str | None:
        return self._id

    @property
    def native(self) -> Any:
        raise FeatureNotSupportedError(
            "Vercel REST backend does not expose an external SDK object",
            backend=_BACKEND,
            op="native",
        )

    def _call(
        self,
        method: str,
        subpath: str,
        payload: Any = None,
        *,
        op: str,
        default_err: type[SandboxError] = SandboxExecutionError,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        token = self._token_loader()
        headers = {"Authorization": f"Bearer {token}"}
        del token
        url = f"{self._api_url}{subpath}"
        try:
            code, body = self._transport(method, url, headers, payload, timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SandboxConnectionError(
                f"Vercel Sandbox connection error: {exc}",
                retryable=True,
                backend=_BACKEND,
                op=op,
            ) from exc
        parsed: dict[str, Any] = {}
        if body:
            try:
                val = json.loads(body.decode("utf-8", errors="replace"))
                if isinstance(val, dict):
                    parsed = val
            except ValueError:
                parsed = {}
        if 200 <= code < 300:
            return parsed
        msg = str(parsed.get("message") or parsed.get("error") or f"HTTP {code}")
        if code in (401, 403):
            raise SandboxAuthenticationError(msg, backend=_BACKEND, op=op)
        if code == 404:
            raise SandboxNotFoundError(msg, backend=_BACKEND, op=op)
        if code == 504:
            raise SandboxTimeoutError(msg, backend=_BACKEND, op=op)
        raise default_err(
            msg,
            retryable=code in (429, 502, 503),
            backend=_BACKEND,
            op=op,
        )

    def execute_command(
        self, command: str, args: list[str] | None = None
    ) -> SandboxResult:
        argv = [command, *(args or [])]
        res = self._call(
            "POST",
            f"/{urllib.parse.quote(self._id, safe='')}/exec",
            {"command": argv},
            op="execute_command",
            timeout=float(self._config_meta.get("timeout_secs", 600)),
        )
        return SandboxResult(
            stdout=str(res.get("stdout", "")),
            stderr=str(res.get("stderr", "")),
            exit_code=int(res.get("exit_code", 0)),
        )

    def execute_code(self, code: str, language: str = "python") -> SandboxResult:
        interp = "python3" if language in ("python", "py") else "node" if language in ("javascript", "js", "node") else "bash"
        flag = "-c" if interp in ("python3", "bash") else "-e"
        return self.execute_command(interp, [flag, code])

    def set_network(self, policy: NetworkPolicy) -> None:
        payload = _network_to_payload(policy, True)
        self._call(
            "PATCH",
            f"/{urllib.parse.quote(self._id, safe='')}/network",
            payload,
            op="network",
        )

    def write_file(self, path: str, content: bytes | str) -> None:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        b64 = base64.b64encode(raw).decode("ascii")
        self._call(
            "PUT",
            f"/{urllib.parse.quote(self._id, safe='')}/files",
            {"path": path, "content_base64": b64},
            op="write_file",
        )

    def read_file(self, path: str) -> bytes:
        res = self._call(
            "GET",
            f"/{urllib.parse.quote(self._id, safe='')}/files?path={urllib.parse.quote(path, safe='')}",
            op="read_file",
        )
        if "content_base64" in res:
            return base64.b64decode(str(res["content_base64"]))
        return str(res.get("content", "")).encode("utf-8")

    def list_files(self, path: str) -> list[FileInfo]:
        r = self.execute_command("ls", ["-1", path])
        if r.exit_code != 0:
            raise SandboxExecutionError(r.stderr or "ls failed", backend=_BACKEND, op="list_files")
        return [
            FileInfo(path=f"{path.rstrip('/')}/{name}", is_dir=False, size=None)
            for name in r.stdout.splitlines()
            if name.strip()
        ]

    def upload_file(self, local_path: str, remote_path: str) -> None:
        self.write_file(remote_path, Path(local_path).read_bytes())

    def download_file(self, remote_path: str, local_path: str) -> None:
        Path(local_path).write_bytes(self.read_file(remote_path))

    def snapshot(self, kind: SnapshotKind = "filesystem") -> SnapshotInfo:
        raise FeatureNotSupportedError(
            "Vercel Sandbox sessions are ephemeral Active-CPU microVMs; use fly_sprites for snapshots",
            backend=_BACKEND,
            op="snapshot",
        )

    def session_state(self) -> dict[str, Any]:
        return {"sandbox_id": self._id, "api_url": self._api_url, "config": self._config_meta}

    def destroy(self) -> None:
        """Delete sandbox and confirm terminal teardown state to prevent post-ACK zombie egress."""
        q_id = urllib.parse.quote(self._id, safe="")
        try:
            self._call("DELETE", f"/{q_id}", op="destroy")
        except SandboxNotFoundError:
            return
        for _ in range(self._teardown_polls):
            try:
                st = self._call("GET", f"/{q_id}", op="destroy_confirm")
            except SandboxNotFoundError:
                return
            state = str(st.get("state") or st.get("status") or "").lower()
            if state in _TERMINAL_STATES:
                return
            if self._teardown_interval > 0:
                time.sleep(self._teardown_interval)


class VercelClient:
    """Backend factory for Vercel Active-CPU Sandboxes."""

    capabilities = BackendCapabilities(
        commands=True,
        cpu_limits=True,
        dockerfile=False,
        sessions=True,
        directory_transfer=True,
        network_modes=frozenset({"public", "none", "allowlist"}),
        expose_port=False,
        suspend_wake=False,
        resource_usage=True,
        image_based=False,
        docker=False,
    )

    def __init__(
        self,
        *,
        api_url: str | None = None,
        token_loader: Callable[[], str] | None = None,
        transport: TransportFn | None = None,
    ) -> None:
        self._api_url = (
            api_url
            or os.environ.get("VERCEL_SANDBOX_API_URL", _DEFAULT_API_URL)
        ).rstrip("/")
        self._token_loader = token_loader or (
            lambda: _load_secret_token(
                "VERCEL_TOKEN",
                "VERCEL_TOKEN_FILE",
                ".config/compute-offload/vercel-token",
            )
        )
        self._transport = transport or _default_transport

    def create(self, config: SandboxConfig) -> VercelSession:
        if config.docker:
            raise SandboxConfigurationError(
                "Vercel Sandbox microVMs do not run nested Docker daemons; use daytona",
                backend=_BACKEND,
                op="create",
            )
        if config.gpu:
            raise SandboxConfigurationError(
                "Vercel Sandbox does not support GPUs; use modal or daytona",
                backend=_BACKEND,
                op="create",
            )
        net = _network_to_payload(config.network, config.allow_internet)
        opts = dict(config.backend_options or {})
        teardown_polls = int(opts.pop("teardown_confirm_polls", 10))
        teardown_interval = float(opts.pop("teardown_poll_interval_secs", 0.2))
        payload: dict[str, Any] = {
            "billing_mode": "active_cpu",
            "vcpus": max(1, int(round(config.cpu))),
            "memory_mb": max(512, int(config.memory_mb)),
            "timeout_seconds": int(config.timeout_secs),
            "network": net,
            "labels": dict(config.labels or {}),
            **opts,
        }
        if config.env_vars:
            # Passed only inside create payload over TLS, never logged
            payload["env"] = dict(config.env_vars)
        if config.workdir:
            payload["workdir"] = config.workdir

        token = self._token_loader()
        headers = {"Authorization": f"Bearer {token}"}
        del token
        try:
            code, body = self._transport("POST", self._api_url, headers, payload, 60.0)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SandboxConnectionError(
                f"Could not connect to Vercel Sandbox API: {exc}",
                retryable=True,
                backend=_BACKEND,
                op="create",
            ) from exc
        parsed = json.loads(body.decode("utf-8", errors="replace")) if body else {}
        if not (200 <= code < 300):
            msg = str(parsed.get("message") or f"HTTP {code}")
            if code in (401, 403):
                raise SandboxAuthenticationError(msg, backend=_BACKEND, op="create")
            raise SandboxCreationError(
                msg, retryable=code in (429, 502, 503), backend=_BACKEND, op="create"
            )
        sb_id = str(parsed.get("id") or parsed.get("sandbox_id") or "")
        if not sb_id:
            raise SandboxCreationError(
                "Vercel API did not return a sandbox id", backend=_BACKEND, op="create"
            )
        return VercelSession(
            sandbox_id=sb_id,
            api_url=self._api_url,
            token_loader=self._token_loader,
            transport=self._transport,
            config_meta={"cpu": config.cpu, "memory_mb": config.memory_mb, "timeout_secs": config.timeout_secs},
            teardown_confirm_polls=teardown_polls,
            teardown_poll_interval_secs=teardown_interval,
        )

    def resume(self, data: dict[str, Any]) -> VercelSession:
        sb_id = str(data.get("sandbox_id") or "")
        if not sb_id:
            raise SandboxConfigurationError("Missing sandbox_id in session_state", backend=_BACKEND, op="resume")
        return VercelSession(
            sandbox_id=sb_id,
            api_url=str(data.get("api_url") or self._api_url),
            token_loader=self._token_loader,
            transport=self._transport,
            config_meta=dict(data.get("config") or {}),
        )

    def list_sandboxes(self, labels: dict[str, str]) -> list[SandboxListing]:
        token = self._token_loader()
        headers = {"Authorization": f"Bearer {token}"}
        del token
        code, body = self._transport("GET", self._api_url, headers, None, 30.0)
        parsed = json.loads(body.decode("utf-8", errors="replace")) if body else {}
        if not (200 <= code < 300):
            raise SandboxError(f"Vercel list_sandboxes HTTP {code}", backend=_BACKEND, op="list_sandboxes")
        items = parsed.get("sandboxes") or []
        out: list[SandboxListing] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            sb_labels = dict(it.get("labels") or {})
            if all(sb_labels.get(k) == v for k, v in labels.items()):
                sid = str(it.get("id") or "")
                out.append(
                    SandboxListing(
                        provider_resource_id=sid,
                        labels=sb_labels,
                        state=str(it.get("state") or "running"),
                        created_at=None,
                        session_state=SandboxSessionState(
                            backend=_BACKEND,
                            data={"sandbox_id": sid, "api_url": self._api_url},
                        ),
                    )
                )
        return out

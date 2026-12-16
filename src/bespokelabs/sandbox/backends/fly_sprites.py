"""Fly Sprites backend (NVMe checkpoint/hibernate + confirmed terminal teardown).

Talks to the Fly Sprites REST API using the Python standard library only.
Supports credentials via ``SPRITE_TOKEN`` or a strict ``0600`` token file at
``SPRITE_TOKEN_FILE`` (defaulting to ``~/.config/compute-offload/sprite-token``).
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import time
from typing import Any, Callable
import urllib.parse

from bespokelabs.sandbox.backends.vercel import (
    TransportFn,
    _default_transport,
    _load_secret_token,
)
from bespokelabs.sandbox.exceptions import (
    FeatureNotSupportedError,
    SandboxAuthenticationError,
    SandboxConfigurationError,
    SandboxConnectionError,
    SandboxCreationError,
    SandboxExecutionError,
    SandboxNotFoundError,
    SandboxTimeoutError,
)
from bespokelabs.sandbox.types import (
    BackendCapabilities,
    FileInfo,
    SandboxConfig,
    SandboxResult,
    SnapshotInfo,
    SnapshotKind,
)

_BACKEND = "fly_sprites"
_DEFAULT_API_URL = "https://api.sprites.dev/v1"
_TERMINAL_STATES = frozenset({"destroyed", "deleted", "stopped", "terminated"})


class FlySpritesSession:
    """Live Fly Sprite microVM supporting sub-second NVMe suspend/wake and snapshots."""

    def __init__(
        self,
        *,
        sprite_id: str,
        api_url: str,
        token_loader: Callable[[], str],
        transport: TransportFn,
        config_meta: dict[str, Any],
        teardown_confirm_polls: int = 10,
        teardown_poll_interval_secs: float = 0.2,
    ) -> None:
        self._id = sprite_id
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
            "Fly Sprites REST backend does not expose an external SDK object",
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
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        token = self._token_loader()
        headers = {"Authorization": f"Bearer {token}"}
        del token
        try:
            code, body = self._transport(
                method, f"{self._api_url}{subpath}", headers, payload, timeout
            )
        except OSError as exc:
            raise SandboxConnectionError(
                f"Fly Sprites connection error: {exc}",
                retryable=True,
                backend=_BACKEND,
                op=op,
            ) from exc
        parsed = json.loads(body.decode("utf-8", errors="replace")) if body else {}
        if 200 <= code < 300:
            return parsed if isinstance(parsed, dict) else {}
        msg = str((parsed if isinstance(parsed, dict) else {}).get("message") or f"HTTP {code}")
        if code in (401, 403):
            raise SandboxAuthenticationError(msg, backend=_BACKEND, op=op)
        if code == 404:
            raise SandboxNotFoundError(msg, backend=_BACKEND, op=op)
        if code == 504:
            raise SandboxTimeoutError(msg, backend=_BACKEND, op=op)
        raise SandboxExecutionError(
            msg, retryable=code in (429, 502, 503), backend=_BACKEND, op=op
        )

    def execute_command(
        self, command: str, args: list[str] | None = None
    ) -> SandboxResult:
        argv = [command, *(args or [])]
        q_id = urllib.parse.quote(self._id, safe="")
        res = self._call(
            "POST",
            f"/sprites/{q_id}/exec",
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

    def suspend(self) -> None:
        """Hibernate Sprite to NVMe (~300 ms checkpoint, $0 compute while idle)."""
        q_id = urllib.parse.quote(self._id, safe="")
        self._call("POST", f"/sprites/{q_id}/hibernate", {}, op="suspend")

    def wake(self) -> None:
        """Wake hibernated Sprite from NVMe (~1 s restore)."""
        q_id = urllib.parse.quote(self._id, safe="")
        self._call("POST", f"/sprites/{q_id}/wake", {}, op="wake")

    def snapshot(self, kind: SnapshotKind = "filesystem") -> SnapshotInfo:
        q_id = urllib.parse.quote(self._id, safe="")
        res = self._call(
            "POST",
            f"/sprites/{q_id}/checkpoints",
            {"kind": kind},
            op="snapshot",
        )
        snap_id = str(res.get("checkpoint_id") or res.get("id") or f"chk-{self._id}")
        return SnapshotInfo(snapshot_id=snap_id, backend=_BACKEND, kind=kind)

    def write_file(self, path: str, content: bytes | str) -> None:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        q_id = urllib.parse.quote(self._id, safe="")
        self._call(
            "PUT",
            f"/sprites/{q_id}/files",
            {"path": path, "content_base64": base64.b64encode(raw).decode("ascii")},
            op="write_file",
        )

    def read_file(self, path: str) -> bytes:
        q_id = urllib.parse.quote(self._id, safe="")
        q_path = urllib.parse.quote(path, safe="")
        res = self._call("GET", f"/sprites/{q_id}/files?path={q_path}", op="read_file")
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

    def session_state(self) -> dict[str, Any]:
        return {"sprite_id": self._id, "api_url": self._api_url, "config": self._config_meta}

    def destroy(self) -> None:
        q_id = urllib.parse.quote(self._id, safe="")
        try:
            self._call("DELETE", f"/sprites/{q_id}", op="destroy")
        except SandboxNotFoundError:
            return
        for _ in range(self._teardown_polls):
            try:
                st = self._call("GET", f"/sprites/{q_id}", op="destroy_confirm")
            except SandboxNotFoundError:
                return
            if str(st.get("state") or "").lower() in _TERMINAL_STATES:
                return
            if self._teardown_interval > 0:
                time.sleep(self._teardown_interval)


class FlySpritesClient:
    """Backend factory for Fly Sprites NVMe-hibernating microVMs."""

    capabilities = BackendCapabilities(
        commands=True,
        cpu_limits=True,
        dockerfile=False,
        sessions=True,
        directory_transfer=True,
        network_modes=frozenset({"public"}),
        snapshot_kinds=frozenset({"filesystem", "memory"}),
        expose_port=False,
        suspend_wake=True,
        resource_usage=True,
        image_based=True,
        docker=True,
    )

    def __init__(
        self,
        *,
        api_url: str | None = None,
        token_loader: Callable[[], str] | None = None,
        transport: TransportFn | None = None,
    ) -> None:
        self._api_url = (
            api_url or os.environ.get("FLY_SPRITES_API_URL", _DEFAULT_API_URL)
        ).rstrip("/")
        self._token_loader = token_loader or (
            lambda: _load_secret_token(
                "SPRITE_TOKEN",
                "SPRITE_TOKEN_FILE",
                ".config/compute-offload/sprite-token",
            )
        )
        self._transport = transport or _default_transport

    def create(self, config: SandboxConfig) -> FlySpritesSession:
        opts = dict(config.backend_options or {})
        teardown_polls = int(opts.pop("teardown_confirm_polls", 10))
        teardown_interval = float(opts.pop("teardown_poll_interval_secs", 0.2))
        payload: dict[str, Any] = {
            "vcpus": max(1, int(round(config.cpu))),
            "ram_mb": max(512, int(config.memory_mb)),
            "ttl_seconds": int(config.timeout_secs),
            "idle_hibernate_seconds": int(opts.pop("idle_hibernate_seconds", 30)),
            "labels": dict(config.labels or {}),
            **opts,
        }
        if config.snapshot_id:
            payload["checkpoint_id"] = config.snapshot_id
        elif config.image:
            payload["image"] = config.image
        if config.env_vars:
            payload["env"] = dict(config.env_vars)

        token = self._token_loader()
        headers = {"Authorization": f"Bearer {token}"}
        del token
        try:
            code, body = self._transport(
                "POST", f"{self._api_url}/sprites", headers, payload, 60.0
            )
        except OSError as exc:
            raise SandboxConnectionError(
                f"Could not connect to Fly Sprites API: {exc}",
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
        sp_id = str(parsed.get("id") or parsed.get("sprite_id") or "")
        if not sp_id:
            raise SandboxCreationError(
                "Fly Sprites API did not return a sprite id",
                backend=_BACKEND,
                op="create",
            )
        return FlySpritesSession(
            sprite_id=sp_id,
            api_url=self._api_url,
            token_loader=self._token_loader,
            transport=self._transport,
            config_meta={"cpu": config.cpu, "memory_mb": config.memory_mb, "timeout_secs": config.timeout_secs},
            teardown_confirm_polls=teardown_polls,
            teardown_poll_interval_secs=teardown_interval,
        )

    def resume(self, data: dict[str, Any]) -> FlySpritesSession:
        sp_id = str(data.get("sprite_id") or "")
        if not sp_id:
            raise SandboxConfigurationError(
                "Missing sprite_id in session_state", backend=_BACKEND, op="resume"
            )
        return FlySpritesSession(
            sprite_id=sp_id,
            api_url=str(data.get("api_url") or self._api_url),
            token_loader=self._token_loader,
            transport=self._transport,
            config_meta=dict(data.get("config") or {}),
        )

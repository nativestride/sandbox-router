"""Fly.io Sprites 2 backend (API 2026-12-01: checkpoint + fork, custom OCI images with systemd,
strict egress policies, scoped fm2_ tokens, per-Sprite spend limits, and confirmed teardown).

Talks to the Sprites 2 OpenAPI (``https://api.sprites.dev/v1`` with header
``Sprites-Api-Version: 2026-12-01``) using the Python standard library only.
Does NOT call removed Sprites 1 endpoints (``fs/read``, ``fs/list``, ``services/signal``, ``/proxy``).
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
import uuid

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
SPRITES_2_API_VERSION = "2026-12-01"
_TERMINAL_STATES = frozenset({"destroyed", "deleted", "stopped", "terminated", "cold"})


def _parse_sprites2_body(body: bytes, *, op: str) -> dict[str, Any]:
    """Parse JSON or multi-line NDJSON stream responses from Sprites 2 (2026-12-01)."""
    if not body:
        return {}
    text = body.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) == 1:
        obj = json.loads(lines[0])
        if isinstance(obj, dict) and obj.get("type") == "error":
            err = obj.get("error") or {}
            raise SandboxExecutionError(
                f"{err.get('code', 'sprites2_error')}: {err.get('message', err)}",
                backend=_BACKEND,
                op=op,
            )
        return obj if isinstance(obj, dict) else {"items": obj}
    merged: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    for ln in lines:
        ev = json.loads(ln)
        if not isinstance(ev, dict):
            continue
        events.append(ev)
        if ev.get("type") == "error":
            err = ev.get("error") or {}
            raise SandboxExecutionError(
                f"{err.get('code', 'sprites2_error')}: {err.get('message', err)}",
                backend=_BACKEND,
                op=op,
            )
        merged.update(ev)
        if isinstance(ev.get("sprite"), dict):
            merged.update(ev["sprite"])
    merged["events"] = events
    return merged


class FlySpritesSession:
    """Live Fly.io Sprites 2 microVM (iad) supporting checkpoint/fork, suspend/start, and strict egress."""

    def __init__(
        self,
        *,
        sprite_id: str,
        api_url: str,
        token_loader: Callable[[], str],
        transport: TransportFn,
        config_meta: dict[str, Any],
        scoped_token: str | None = None,
        teardown_confirm_polls: int = 10,
        teardown_poll_interval_secs: float = 0.2,
    ) -> None:
        self._id = sprite_id
        self._api_url = api_url.rstrip("/")
        self._token_loader = token_loader
        self._transport = transport
        self._config_meta = config_meta
        self._scoped_token = scoped_token
        self._teardown_polls = max(1, teardown_confirm_polls)
        self._teardown_interval = max(0.0, teardown_poll_interval_secs)

    @property
    def provider_resource_id(self) -> str | None:
        return self._id

    @property
    def scoped_token(self) -> str | None:
        return self._scoped_token

    @property
    def native(self) -> Any:
        raise FeatureNotSupportedError(
            "Fly Sprites 2 REST backend does not expose an external SDK object",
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
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        token = self._token_loader()
        headers = {
            "Authorization": f"Bearer {token}",
            "Sprites-Api-Version": SPRITES_2_API_VERSION,
            **(extra_headers or {}),
        }
        del token
        try:
            code, body = self._transport(
                method, f"{self._api_url}{subpath}", headers, payload, timeout
            )
        except OSError as exc:
            raise SandboxConnectionError(
                f"Fly Sprites 2 connection error: {exc}",
                retryable=True,
                backend=_BACKEND,
                op=op,
            ) from exc
        if 200 <= code < 300:
            return _parse_sprites2_body(body, op=op)
        parsed = json.loads(body.decode("utf-8", errors="replace")) if body else {}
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
        timeout_s = float(self._config_meta.get("timeout_secs", 600))
        timeout_ms = max(1_000, min(600_000, int(timeout_s * 1000)))
        res = self._call(
            "POST",
            f"/sprites/{q_id}/exec",
            {"argv": argv, "timeout_ms": timeout_ms, "stream": False},
            op="execute_command",
            timeout=timeout_s + 5.0,
        )
        exit_code = int(res.get("exit_status", res.get("exit_code", 0)))
        return SandboxResult(
            stdout=str(res.get("stdout", "")),
            stderr=str(res.get("stderr", "")),
            exit_code=exit_code,
        )

    def execute_code(self, code: str, language: str = "python") -> SandboxResult:
        interp = (
            "python3"
            if language in ("python", "py")
            else "node"
            if language in ("javascript", "js", "node")
            else "bash"
        )
        flag = "-c" if interp in ("python3", "bash") else "-e"
        return self.execute_command(interp, [flag, code])

    def suspend(self) -> None:
        """Suspend Sprite VM state (`POST /v1/sprites/{name}/suspend`; <= 16 GB RAM)."""
        q_id = urllib.parse.quote(self._id, safe="")
        self._call("POST", f"/sprites/{q_id}/suspend", {}, op="suspend")

    def wake(self) -> None:
        """Start/resume Sprite (`POST /v1/sprites/{name}/start`)."""
        q_id = urllib.parse.quote(self._id, safe="")
        self._call("POST", f"/sprites/{q_id}/start", {}, op="wake")

    def snapshot(self, kind: SnapshotKind = "filesystem") -> SnapshotInfo:
        """Create a Sprites 2 checkpoint (`POST /v1/sprites/{name}/checkpoint`)."""
        q_id = urllib.parse.quote(self._id, safe="")
        res = self._call(
            "POST",
            f"/sprites/{q_id}/checkpoint",
            {"comment": f"snapshot ({kind})"},
            op="snapshot",
        )
        ckpt_id = str(res.get("id") or res.get("checkpoint_id") or "v1")
        return SnapshotInfo(
            snapshot_id=f"{self._id}@{ckpt_id}", backend=_BACKEND, kind=kind
        )

    def fork(
        self,
        checkpoint_id: str,
        *,
        new_sprite_name: str | None = None,
        ephemeral_disk: bool = False,
    ) -> FlySpritesSession:
        """Fork an independent Sprites 2 microVM from a checkpoint (`POST /v1/sprites/{name}/fork`)."""
        q_id = urllib.parse.quote(self._id, safe="")
        ckpt = checkpoint_id.split("@", 1)[-1]
        target_name = new_sprite_name or f"{self._id}-fork-{uuid.uuid4().hex[:8]}"
        res = self._call(
            "POST",
            f"/sprites/{q_id}/fork",
            {
                "id": ckpt,
                "new_sprite_name": target_name,
                "ephemeral_disk": ephemeral_disk,
            },
            op="fork",
        )
        forked_id = str(res.get("sprite_name") or res.get("name") or target_name)
        return FlySpritesSession(
            sprite_id=forked_id,
            api_url=self._api_url,
            token_loader=self._token_loader,
            transport=self._transport,
            config_meta=dict(self._config_meta),
            teardown_confirm_polls=self._teardown_polls,
            teardown_poll_interval_secs=self._teardown_interval,
        )

    def write_file(self, path: str, content: bytes | str) -> None:
        """Write file via Sprites 2 `PUT /v1/sprites/{name}/fs/write` (`application/octet-stream`)."""
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        q_id = urllib.parse.quote(self._id, safe="")
        q_path = urllib.parse.quote(path, safe="/")
        self._call(
            "PUT",
            f"/sprites/{q_id}/fs/write?path={q_path}&mkdirParents=true",
            raw,
            op="write_file",
            extra_headers={"Content-Type": "application/octet-stream"},
        )

    def read_file(self, path: str) -> bytes:
        """Read exact binary file via `POST /v1/sprites/{name}/exec` with `output_encoding=base64`
        (Sprites 2 removed Sprites 1's `fs/read` endpoint)."""
        q_id = urllib.parse.quote(self._id, safe="")
        res = self._call(
            "POST",
            f"/sprites/{q_id}/exec",
            {
                "argv": ["cat", path],
                "output_encoding": "base64",
                "stream": False,
                "timeout_ms": 60_000,
            },
            op="read_file",
        )
        exit_code = int(res.get("exit_status", res.get("exit_code", 0)))
        if exit_code != 0:
            err_b64 = str(res.get("stderr", ""))
            err_txt = base64.b64decode(err_b64).decode("utf-8", errors="replace") if err_b64 else f"cat exited {exit_code}"
            raise SandboxExecutionError(err_txt, backend=_BACKEND, op="read_file")
        out_b64 = str(res.get("stdout", ""))
        return base64.b64decode(out_b64) if out_b64 else b""

    def list_files(self, path: str) -> list[FileInfo]:
        """List files via `exec` (Sprites 2 removed Sprites 1's `fs/list` endpoint)."""
        r = self.execute_command("ls", ["-1", path])
        if r.exit_code != 0:
            raise SandboxExecutionError(
                r.stderr or "ls failed", backend=_BACKEND, op="list_files"
            )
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
        return {
            "sprite_id": self._id,
            "api_url": self._api_url,
            "api_version": SPRITES_2_API_VERSION,
            "config": self._config_meta,
        }

    def destroy(self) -> None:
        q_id = urllib.parse.quote(self._id, safe="")
        if self._scoped_token:
            tok = self._scoped_token
            self._scoped_token = None
            try:
                self._call("POST", "/tokens/revoke", {"token": tok}, op="revoke_token")
            except Exception:
                pass
        try:
            self._call("DELETE", f"/sprites/{q_id}", op="destroy")
        except SandboxNotFoundError:
            return
        for _ in range(self._teardown_polls):
            try:
                st = self._call("GET", f"/sprites/{q_id}", op="destroy_confirm")
            except SandboxNotFoundError:
                return
            state_val = str(st.get("status") or st.get("state") or "").lower()
            if state_val in _TERMINAL_STATES:
                return
            if self._teardown_interval > 0:
                time.sleep(self._teardown_interval)


class FlySpritesClient:
    """Backend factory for Fly.io Sprites 2 (`2026-12-01`, Virginia `iad` region)."""

    capabilities = BackendCapabilities(
        commands=True,
        cpu_limits=True,
        dockerfile=False,
        sessions=True,
        directory_transfer=True,
        network_modes=frozenset({"public", "allowlist", "none"}),
        snapshot_kinds=frozenset({"filesystem", "memory"}),
        expose_port=True,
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

    def _raw_call(
        self, method: str, subpath: str, payload: Any, *, op: str
    ) -> dict[str, Any]:
        token = self._token_loader()
        headers = {
            "Authorization": f"Bearer {token}",
            "Sprites-Api-Version": SPRITES_2_API_VERSION,
        }
        del token
        try:
            code, body = self._transport(
                method, f"{self._api_url}{subpath}", headers, payload, 60.0
            )
        except OSError as exc:
            raise SandboxConnectionError(
                f"Could not connect to Fly Sprites 2 API: {exc}",
                retryable=True,
                backend=_BACKEND,
                op=op,
            ) from exc
        if 200 <= code < 300:
            return _parse_sprites2_body(body, op=op)
        parsed = json.loads(body.decode("utf-8", errors="replace")) if body else {}
        msg = str((parsed if isinstance(parsed, dict) else {}).get("message") or f"HTTP {code}")
        if code in (401, 403):
            raise SandboxAuthenticationError(msg, backend=_BACKEND, op=op)
        raise SandboxCreationError(
            msg, retryable=code in (429, 502, 503), backend=_BACKEND, op=op
        )

    def create(self, config: SandboxConfig) -> FlySpritesSession:
        opts = dict(config.backend_options or {})
        teardown_polls = int(opts.pop("teardown_confirm_polls", 10))
        teardown_interval = float(opts.pop("teardown_poll_interval_secs", 0.2))
        ephemeral_disk = bool(opts.pop("ephemeral_disk", False))
        spend_limit_cents = opts.pop("spend_limit_cents", None)
        mint_scoped = bool(opts.pop("mint_scoped_token", False))
        sprite_name = str(opts.pop("name", f"sb-{uuid.uuid4().hex[:10]}")).lower().replace("--", "-")

        max_cpus = max(1, min(16, int(round(config.cpu))))
        max_ram_gb = min(32.0, max(0.5, round(config.memory_mb / 1024.0, 2)))
        idle_ms = int(opts.pop("idle_hibernate_seconds", 30)) * 1000
        auto_idle = opts.pop("auto_idle", "warm" if (ephemeral_disk or max_ram_gb > 16.0) else "suspend")

        if config.snapshot_id and "@" in config.snapshot_id:
            base_sprite, ckpt_id = config.snapshot_id.split("@", 1)
            q_base = urllib.parse.quote(base_sprite, safe="")
            parsed = self._raw_call(
                "POST",
                f"/sprites/{q_base}/fork",
                {
                    "id": ckpt_id,
                    "new_sprite_name": sprite_name,
                    "ephemeral_disk": ephemeral_disk,
                },
                op="fork",
            )
            sp_id = str(parsed.get("sprite_name") or parsed.get("name") or sprite_name)
            q_sp = urllib.parse.quote(sp_id, safe="")
            self._raw_call(
                "PUT",
                f"/sprites/{q_sp}",
                {
                    "config": {
                        "max_cpus": max_cpus,
                        "max_ram_gb": max_ram_gb,
                        "auto_idle": auto_idle,
                        "idle_timeout_ms": idle_ms,
                    }
                },
                op="configure_fork",
            )
        else:
            if config.image and (":latest" in config.image or (":" not in config.image and "@sha256:" not in config.image)):
                raise SandboxConfigurationError(
                    "Sprites 2 refuses untagged or :latest images; specify an explicit tag or @sha256: digest",
                    backend=_BACKEND,
                    op="create",
                )
            sp_cfg: dict[str, Any] = {
                "max_cpus": max_cpus,
                "max_ram_gb": max_ram_gb,
                "ephemeral_disk": ephemeral_disk,
                "auto_idle": auto_idle,
                "idle_timeout_ms": idle_ms,
                "init": str(opts.pop("init", "auto")),
            }
            if config.image:
                sp_cfg["image_url"] = config.image
            if "image_auth" in opts:
                sp_cfg["image_auth"] = opts.pop("image_auth")
            if "max_disk_gb" in opts:
                sp_cfg["max_disk_gb"] = opts.pop("max_disk_gb")
            create_payload: dict[str, Any] = {"name": sprite_name, "config": sp_cfg}
            if config.labels:
                create_payload["labels"] = [f"{k}:{v}" for k, v in config.labels.items()]
            parsed = self._raw_call("POST", "/sprites", create_payload, op="create")
            sp_id = str(parsed.get("name") or parsed.get("id") or parsed.get("sprite_id") or sprite_name)

        q_sp = urllib.parse.quote(sp_id, safe="")
        # Sprites 2 requires spend_limit to be sent in a dedicated PUT request.
        if spend_limit_cents is not None and int(spend_limit_cents) > 0:
            self._raw_call(
                "PUT",
                f"/sprites/{q_sp}",
                {"spend_limit": {"amount_cents": int(spend_limit_cents)}},
                op="spend_limit",
            )

        # Strict egress network policy (`rules`) when NetworkPolicy is allowlist or none.
        if config.network and config.network.mode in ("allowlist", "none"):
            if config.network.mode == "none" or not config.network.domains:
                rules = [{"domain": "*", "action": "deny"}]
            else:
                rules = [{"domain": dom, "action": "allow"} for dom in config.network.domains]
            self._raw_call(
                "POST",
                f"/sprites/{q_sp}/policy/network",
                {"rules": rules},
                op="network_policy",
            )

        scoped_tok: str | None = None
        if mint_scoped:
            tok_res = self._raw_call(
                "POST",
                "/tokens",
                {
                    "ttl": max(60, min(86_400, int(config.timeout_secs))),
                    "name_prefix": sp_id,
                    "description": f"scoped token for {sp_id}",
                },
                op="mint_token",
            )
            scoped_tok = str(tok_res.get("token") or "") or None

        return FlySpritesSession(
            sprite_id=sp_id,
            api_url=self._api_url,
            token_loader=self._token_loader,
            transport=self._transport,
            config_meta={
                "cpu": config.cpu,
                "memory_mb": config.memory_mb,
                "timeout_secs": config.timeout_secs,
                "region": "iad",
            },
            scoped_token=scoped_tok,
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

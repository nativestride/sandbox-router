"""Google Cloud Run Jobs Gen2 detached job backend (Always Free 240k vCPU-s + 450k GiB-s).

Implements ``SandboxJobBackend`` using the Python standard library only, reading
short-lived OAuth2 Bearer tokens from ``GCP_TOKEN`` or ``0600`` ``~/.config/compute-offload/gcp-token``.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any, Callable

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
    SandboxExecutionError,
    SandboxNotFoundError,
)
from bespokelabs.sandbox.types import (
    BackendCapabilities,
    JobSpec,
    JobState,
    JobStatus,
    SandboxConfig,
)

_BACKEND = "google_cloud_run"
_DEFAULT_API_URL = "https://run.googleapis.com/v2"


class GoogleCloudRunClient:
    """Detached job backend for Google Cloud Run Jobs Gen2."""

    supports_sessions = False
    capabilities = BackendCapabilities(
        commands=True,
        cpu_limits=True,
        dockerfile=False,
        sessions=False,
        directory_transfer=False,
        network_modes=frozenset({"public"}),
        image_based=True,
        docker=False,
    )

    def __init__(
        self,
        *,
        project_id: str | None = None,
        region: str | None = None,
        api_url: str | None = None,
        token_loader: Callable[[], str] | None = None,
        transport: TransportFn | None = None,
    ) -> None:
        self._project = project_id or os.environ.get("GCP_OFFLOAD_PROJECT_ID", "ns-factory-offload")
        self._region = region or os.environ.get("GCP_OFFLOAD_REGION", "europe-west1")
        self._api_url = (api_url or _DEFAULT_API_URL).rstrip("/")
        self._token_loader = token_loader or (
            lambda: _load_secret_token(
                "GCP_TOKEN",
                "GCP_TOKEN_FILE",
                ".config/compute-offload/gcp-token",
            )
        )
        self._transport = transport or _default_transport

    def create(self, config: SandboxConfig) -> Any:
        raise FeatureNotSupportedError(
            "google_cloud_run runs detached jobs via submit_job(), not interactive sessions",
            backend=_BACKEND,
            op="create",
        )

    def resume(self, data: dict[str, Any]) -> Any:
        raise FeatureNotSupportedError(
            "google_cloud_run runs detached jobs via submit_job(), not interactive sessions",
            backend=_BACKEND,
            op="resume",
        )

    def _call(self, method: str, url: str, payload: Any, *, op: str) -> dict[str, Any]:
        token = self._token_loader()
        headers = {"Authorization": f"Bearer {token}"}
        del token
        try:
            code, body = self._transport(method, url, headers, payload, 60.0)
        except OSError as exc:
            raise SandboxConnectionError(
                f"Cloud Run API connection error: {exc}",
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
        raise SandboxExecutionError(
            msg, retryable=code in (429, 502, 503), backend=_BACKEND, op=op
        )

    def submit_job(self, spec: JobSpec) -> str:
        if not spec.image:
            raise SandboxConfigurationError(
                "google_cloud_run JobSpec requires an OCI container image",
                backend=_BACKEND,
                op="submit_job",
            )
        opts = dict(spec.backend_options or {})
        project = str(opts.get("project_id") or self._project)
        region = str(opts.get("region") or self._region)
        parent = f"projects/{project}/locations/{region}"
        job_name = str(opts.get("job_name") or f"ns-job-{uuid.uuid4().hex[:10]}")
        argv = (
            ["/bin/sh", "-c", spec.command]
            if isinstance(spec.command, str)
            else list(spec.command)
        )
        # Ensure job definition exists (idempotent create or direct run if pre-created)
        if not opts.get("skip_job_create"):
            self._call(
                "POST",
                f"{self._api_url}/{parent}/jobs?jobId={job_name}",
                {
                    "labels": dict(spec.labels or {}),
                    "template": {
                        "template": {
                            "executionEnvironment": "EXECUTION_ENVIRONMENT_GEN2",
                            "timeout": f"{int(spec.timeout_secs)}s",
                            "containers": [
                                {
                                    "image": spec.image,
                                    "command": [argv[0]],
                                    "args": argv[1:],
                                    "resources": {
                                        "limits": {
                                            "cpu": str(max(1, int(round(spec.cpu)))),
                                            "memory": f"{max(512, int(spec.memory_mb))}Mi",
                                        }
                                    },
                                }
                            ],
                        }
                    },
                },
                op="create_job",
            )
        env_items = [{"name": k, "value": v} for k, v in (spec.env_vars or {}).items()]
        res = self._call(
            "POST",
            f"{self._api_url}/{parent}/jobs/{job_name}:run",
            {
                "overrides": {
                    "taskCount": 1,
                    "timeout": f"{int(spec.timeout_secs)}s",
                    "containerOverrides": [
                        {
                            "args": argv[1:] if len(argv) > 1 else [],
                            "env": env_items,
                        }
                    ],
                }
            },
            op="submit_job",
        )
        exec_name = str(
            res.get("name")
            or (res.get("metadata") or {}).get("name")
            or f"{parent}/jobs/{job_name}/executions/exec-{uuid.uuid4().hex[:8]}"
        )
        return exec_name

    def job_status(self, job_id: str) -> JobStatus:
        res = self._call("GET", f"{self._api_url}/{job_id.lstrip('/')}", None, op="job_status")
        succeeded = int(res.get("succeededCount", 0))
        failed = int(res.get("failedCount", 0))
        cancelled = int(res.get("cancelledCount", 0))
        running = int(res.get("runningCount", 0))
        if cancelled > 0:
            state = JobState.CANCELLED
            code: int | None = None
        elif failed > 0:
            state = JobState.FAILED
            code = 1
        elif succeeded > 0:
            state = JobState.SUCCEEDED
            code = 0
        elif running > 0:
            state = JobState.RUNNING
            code = None
        else:
            state = JobState.PENDING
            code = None
        return JobStatus(job_id=job_id, state=state, exit_code=code, details=res)

    def job_logs(self, job_id: str, tail: int | None = None) -> str:
        st = self.job_status(job_id)
        return str(st.details.get("logUri") or "")

    def cancel_job(self, job_id: str) -> JobStatus:
        self._call("POST", f"{self._api_url}/{job_id.lstrip('/')}:cancel", {}, op="cancel_job")
        return JobStatus(job_id=job_id, state=JobState.CANCELLED, reason="cancelled_by_caller")

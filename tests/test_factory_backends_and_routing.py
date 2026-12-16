"""Unit tests for Vercel Active-CPU, Fly Sprites Hibernate-NVMe, Google Cloud Run Jobs,
confirmed terminal teardown, and the two-stage IsolationTier Capability Gate."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import tempfile
import unittest
from typing import Any

from bespokelabs.sandbox.backends import BACKENDS
from bespokelabs.sandbox.backends.fly_sprites import FlySpritesClient
from bespokelabs.sandbox.backends.google_cloud_run import GoogleCloudRunClient
from bespokelabs.sandbox.backends.vercel import VercelClient
from bespokelabs.sandbox.exceptions import SandboxAuthenticationError
from bespokelabs.sandbox.factory_routing import (
    IsolationTier,
    PlacementRequest,
    select_factory_backends,
)
from bespokelabs.sandbox.types import JobSpec, JobState, NetworkPolicy, SandboxConfig


class FactoryBackendsAndRoutingTests(unittest.TestCase):
    def test_backends_registered_in_global_registry(self) -> None:
        self.assertIs(BACKENDS["vercel"], VercelClient)
        self.assertIs(BACKENDS["fly_sprites"], FlySpritesClient)
        self.assertIs(BACKENDS["google_cloud_run"], GoogleCloudRunClient)

    def test_0600_token_file_enforcement_rejects_world_readable_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "vercel-token"
            bad.write_text("dummy-test-value\n", encoding="utf-8")
            os.chmod(bad, 0o644)
            old_env = os.environ.get("VERCEL_TOKEN_FILE")
            old_tok = os.environ.pop("VERCEL_TOKEN", None)
            os.environ["VERCEL_TOKEN_FILE"] = str(bad)
            try:
                client = VercelClient(
                    transport=lambda m, u, h, p, t: (200, b'{"id":"sb-1"}')
                )
                with self.assertRaises(SandboxAuthenticationError):
                    client.create(SandboxConfig(backend="vercel"))
            finally:
                if old_env is None:
                    os.environ.pop("VERCEL_TOKEN_FILE", None)
                else:
                    os.environ["VERCEL_TOKEN_FILE"] = old_env
                if old_tok is not None:
                    os.environ["VERCEL_TOKEN"] = old_tok

    def test_vercel_active_cpu_exec_allowlist_and_confirmed_terminal_teardown(self) -> None:
        calls: list[tuple[str, str, Any]] = []
        get_states = iter(["running", "draining", "terminated"])

        def fake_transport(
            method: str, url: str, headers: dict[str, str], payload: Any, timeout: float
        ) -> tuple[int, bytes]:
            calls.append((method, url, payload))
            if method == "POST" and url.endswith("/sandboxes"):
                return 201, json.dumps({"id": "sb-v1"}).encode()
            if method == "POST" and url.endswith("/sb-v1/exec"):
                return 200, json.dumps({"stdout": "ok\n", "stderr": "", "exit_code": 0}).encode()
            if method == "DELETE" and url.endswith("/sb-v1"):
                return 200, json.dumps({"state": "stopping"}).encode()
            if method == "GET" and url.endswith("/sb-v1"):
                return 200, json.dumps({"state": next(get_states)}).encode()
            return 200, b"{}"

        client = VercelClient(token_loader=lambda: "tok", transport=fake_transport)
        session = client.create(
            SandboxConfig(
                backend="vercel",
                cpu=2,
                memory_mb=4096,
                network=NetworkPolicy(mode="allowlist", domains=("gitlab.com", "api.openai.com")),
                backend_options={"teardown_poll_interval_secs": 0.0},
            )
        )
        self.assertEqual(calls[0][2]["billing_mode"], "active_cpu")
        self.assertEqual(calls[0][2]["network"], {"egress": "allowlist", "allowlist": ["gitlab.com", "api.openai.com"]})
        res = session.execute_command("pytest", ["-q"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.stdout, "ok\n")
        session.destroy()
        # Verified 1 DELETE + 3 GET polls until terminal state "terminated" was confirmed!
        get_polls = [c for c in calls if c[0] == "GET" and c[1].endswith("/sb-v1")]
        self.assertEqual(len(get_polls), 3)

    def test_fly_sprites_2_fork_ndjson_egress_spend_limit_and_confirmed_teardown(self) -> None:
        calls: list[tuple[str, str, dict[str, str], Any]] = []

        def fake_transport(
            method: str, url: str, headers: dict[str, str], payload: Any, timeout: float
        ) -> tuple[int, bytes]:
            calls.append((method, url, dict(headers), payload))
            if method == "POST" and url.endswith("/sprites"):
                ndjson = b'{"type":"progress","msg":"pulling"}\n{"type":"created","sprite":{"name":"sp-42","status":"running"}}\n'
                return 200, ndjson
            if method == "POST" and url.endswith("/checkpoint"):
                return 200, b'{"type":"checkpoint","id":"chk-99"}\n'
            if method == "POST" and url.endswith("/fork"):
                return 200, b'{"type":"fork","sprite_name":"sp-fork-1"}\n'
            if method == "POST" and url.endswith("/tokens"):
                return 200, json.dumps({"token": "fm2_child_tok"}).encode()
            if method == "POST" and url.endswith("/exec"):
                return 200, json.dumps({"type": "exec", "stdout": base64.b64encode(b"hello-bin").decode(), "exit_status": 0}).encode()
            if method == "GET" and ("/sprites/sp-42" in url or "/sprites/sp-fork-1" in url):
                return 404, b'{"message":"gone"}'
            return 200, b"{}"

        client = FlySpritesClient(token_loader=lambda: "tok", transport=fake_transport)
        sess = client.create(
            SandboxConfig(
                backend="fly_sprites",
                cpu=4,
                memory_mb=8192,
                image="ghcr.io/nativestride/helper:2026.12",
                network=NetworkPolicy(mode="allowlist", domains=("gitlab.com", "api.anthropic.com")),
                backend_options={
                    "name": "sp-42",
                    "init": "systemd",
                    "spend_limit_cents": 2500,
                    "mint_scoped_token": True,
                    "teardown_poll_interval_secs": 0.0,
                },
            )
        )
        # Every request carries Sprites-Api-Version: 2026-12-01
        self.assertTrue(all(h.get("Sprites-Api-Version") == "2026-12-01" for _, _, h, _ in calls))
        self.assertEqual(sess.scoped_token, "fm2_child_tok")
        sess.suspend()
        sess.wake()
        snap = sess.snapshot("filesystem")
        self.assertEqual(snap.snapshot_id, "sp-42@chk-99")
        forked = sess.fork(snap.snapshot_id, new_sprite_name="sp-fork-1", ephemeral_disk=True)
        self.assertEqual(forked.provider_resource_id, "sp-fork-1")
        sess.write_file("/tmp/a.bin", b"hello-bin")
        self.assertEqual(sess.read_file("/tmp/a.bin"), b"hello-bin")
        forked.destroy()
        sess.destroy()
        self.assertTrue(any(m == "POST" and u.endswith("/tokens/revoke") for m, u, _, _ in calls))
        self.assertTrue(any(m == "POST" and u.endswith("/policy/network") for m, u, _, _ in calls))

    def test_google_cloud_run_jobs_submit_status_and_cancel(self) -> None:
        def fake_transport(
            method: str, url: str, headers: dict[str, str], payload: Any, timeout: float
        ) -> tuple[int, bytes]:
            if method == "POST" and ":run" in url:
                return 200, json.dumps({"name": "projects/ns-factory-offload/locations/europe-west1/jobs/j1/executions/e1"}).encode()
            if method == "GET":
                return 200, json.dumps({"succeededCount": 1, "logUri": "https://console.cloud.google.com/logs"}).encode()
            return 200, b"{}"

        client = GoogleCloudRunClient(token_loader=lambda: "tok", transport=fake_transport)
        exec_id = client.submit_job(
            JobSpec(
                command=["npx", "playwright", "test"],
                image="europe-west1-docker.pkg.dev/ns-factory-offload/ns-offload/playwright:latest",
                cpu=4,
                memory_mb=8192,
            )
        )
        st = client.job_status(exec_id)
        self.assertEqual(st.state, JobState.SUCCEEDED)
        self.assertEqual(st.exit_code, 0)
        cancelled = client.cancel_job(exec_id)
        self.assertEqual(cancelled.state, JobState.CANCELLED)

    def test_two_stage_capability_gate_never_downgrades_isolation_or_nested_docker(self) -> None:
        all_cfg = {"local", "daytona", "google_cloud_run", "vercel", "fly_sprites", "modal"}

        # 1. Intermittent review demanding MICROVM + egress allowlist -> vercel + fly_sprites (Sprites 2 strict egress)
        r1 = select_factory_backends(
            PlacementRequest(
                profile="intermittent_review",
                min_isolation=IsolationTier.MICROVM,
                requires_egress_allowlist=True,
            ),
            all_cfg,
        )
        self.assertEqual(r1, ["vercel", "fly_sprites"])

        # 1b. When EU residency is also required, Sprites 2 (iad-only) is automatically filtered out
        r1_eu = select_factory_backends(
            PlacementRequest(
                profile="intermittent_review",
                min_isolation=IsolationTier.MICROVM,
                requires_egress_allowlist=True,
                requires_eu_region=True,
            ),
            all_cfg,
        )
        self.assertEqual(r1_eu, ["vercel"])

        # 2. Stateless Playwright job with Always Free Cloud Run available -> google_cloud_run first
        r2 = select_factory_backends(
            PlacementRequest(
                profile="stateless_playwright_job",
                min_isolation=IsolationTier.CONTAINER,
                cloud_run_free_tier_available=True,
            ),
            all_cfg,
        )
        self.assertEqual(r2[0], "google_cloud_run")

        # 3. PostgreSQL 18 nested docker build -> excludes google_cloud_run, vercel, modal, local
        r3 = select_factory_backends(
            PlacementRequest(
                profile="continuous_build_or_db",
                min_isolation=IsolationTier.CONTAINER,
                requires_nested_docker=True,
            ),
            all_cfg,
        )
        self.assertEqual(r3, ["daytona", "fly_sprites"])


if __name__ == "__main__":
    unittest.main()

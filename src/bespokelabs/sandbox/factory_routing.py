"""Two-stage Capability Gate (IsolationTier) + Billing-Profile Placement Router for Software Factories.

Combines Hourglass's strict fail-closed IsolationTier capability gate with Native Stride's
billing-profile workload router (Active CPU vs Hibernate NVMe vs Always Free Cloud Run vs OCI/Sysbox).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

WorkloadProfile = Literal[
    "intermittent_review",
    "interactive_long_agent",
    "stateless_playwright_job",
    "continuous_build_or_db",
    "parallel_burst",
]


class IsolationTier(IntEnum):
    """Monotonic isolation hierarchy: a routing strategy can never downgrade min_isolation."""

    PROCESS = 10      # local / safehouse
    CONTAINER = 20    # docker / daytona (OCI / Sysbox)
    GVISOR = 30       # google_cloud_run (Gen2 gVisor) / modal
    MICROVM = 40      # vercel / fly_sprites / e2b / boxd / maritime


BACKEND_ISOLATION: dict[str, IsolationTier] = {
    "local": IsolationTier.PROCESS,
    "safehouse": IsolationTier.PROCESS,
    "docker": IsolationTier.CONTAINER,
    "daytona": IsolationTier.CONTAINER,
    "google_cloud_run": IsolationTier.GVISOR,
    "modal": IsolationTier.GVISOR,
    "vercel": IsolationTier.MICROVM,
    "fly_sprites": IsolationTier.MICROVM,
    "e2b": IsolationTier.MICROVM,
    "boxd": IsolationTier.MICROVM,
    "maritime": IsolationTier.MICROVM,
}

BACKEND_SUPPORTS_NESTED_DOCKER: frozenset[str] = frozenset({"daytona", "fly_sprites", "kubernetes"})
BACKEND_SUPPORTS_ALLOWLIST_EGRESS: frozenset[str] = frozenset({"vercel", "fly_sprites", "daytona", "modal", "boxd", "maritime"})
# Sprites 2 currently runs in Virginia (iad) only; EU-resident data workloads stay on EU-capable backends.
BACKEND_SUPPORTS_EU_REGION: frozenset[str] = frozenset({"local", "docker", "daytona", "google_cloud_run", "modal", "vercel", "boxd"})


@dataclass(frozen=True)
class PlacementRequest:
    profile: WorkloadProfile
    min_isolation: IsolationTier = IsolationTier.CONTAINER
    requires_nested_docker: bool = False
    requires_egress_allowlist: bool = False
    requires_eu_region: bool = False
    cloud_run_free_tier_available: bool = True
    local_headroom_available: bool = False


def select_factory_backends(
    req: PlacementRequest,
    configured_backends: set[str] | frozenset[str],
) -> list[str]:
    """Two-stage placement: (1) strict capability gate, (2) billing-model cost ranking."""
    # Stage 1: Fail-closed Capability Gate (never downgrades isolation, docker, egress, or EU residency)
    eligible: set[str] = set()
    for name in configured_backends:
        tier = BACKEND_ISOLATION.get(name)
        if tier is None or tier < req.min_isolation:
            continue
        if req.requires_nested_docker and name not in BACKEND_SUPPORTS_NESTED_DOCKER:
            continue
        if req.requires_egress_allowlist and name not in BACKEND_SUPPORTS_ALLOWLIST_EGRESS:
            continue
        if req.requires_eu_region and name not in BACKEND_SUPPORTS_EU_REGION:
            continue
        eligible.add(name)

    # Stage 2: Billing-Profile Ranking over already-eligible backends
    if req.profile == "intermittent_review":
        # Read-only code/security/QA reviews spend 75-90% waiting on LLM tokens -> Active CPU ($0 wait) first
        order = ["vercel", "fly_sprites", "daytona", "modal", "e2b", "local"]
    elif req.profile == "interactive_long_agent":
        # Long sessions (>= 30m) with human checkpoints -> Hibernate NVMe ($0 idle) first
        order = ["fly_sprites", "vercel", "daytona", "modal", "local"]
    elif req.profile == "stateless_playwright_job":
        # Stateless browser/package jobs -> Cloud Run Gen2 Always Free ($0/mo up to 240k vCPU-s) first
        order = (
            ["google_cloud_run", "daytona", "fly_sprites", "vercel", "modal", "local"]
            if req.cloud_run_free_tier_available
            else ["daytona", "google_cloud_run", "fly_sprites", "vercel", "modal", "local"]
        )
    elif req.profile == "parallel_burst":
        # Mutation testing / large parallel sweeps -> Modal ($30 Starter) + Cloud Run + Daytona
        order = ["modal", "google_cloud_run", "daytona", "fly_sprites", "vercel", "local"]
    else:
        # continuous_build_or_db (dev / ci_fixer / PG18 containers)
        cloud = ["daytona", "fly_sprites", "modal", "vercel"]
        order = (["local"] + cloud) if req.local_headroom_available else (cloud + ["local"])

    return [b for b in order if b in eligible]

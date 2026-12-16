"""Backend client registry."""

from __future__ import annotations

from bespokelabs.sandbox.backends.boxd import BoxdClient
from bespokelabs.sandbox.backends.daytona import DaytonaClient
from bespokelabs.sandbox.backends.docker import DockerClient
from bespokelabs.sandbox.backends.e2b import E2BClient
from bespokelabs.sandbox.backends.fly_sprites import FlySpritesClient
from bespokelabs.sandbox.backends.gcp_batch import GcpBatchClient
from bespokelabs.sandbox.backends.google_cloud_run import GoogleCloudRunClient
from bespokelabs.sandbox.backends.kubernetes import KubernetesClient
from bespokelabs.sandbox.backends.local import LocalClient
from bespokelabs.sandbox.backends.maritime import MaritimeClient
from bespokelabs.sandbox.backends.modal import ModalClient
from bespokelabs.sandbox.backends.monty import MontyClient
from bespokelabs.sandbox.backends.novita import NovitaClient
from bespokelabs.sandbox.backends.ray import RayClient
from bespokelabs.sandbox.backends.runpod import RunpodClient
from bespokelabs.sandbox.backends.safehouse import SafehouseClient
from bespokelabs.sandbox.backends.tensorlake import TensorlakeClient
from bespokelabs.sandbox.backends.vercel import VercelClient

# Maps backend name -> backend client class. A client is the per-provider
# factory: instantiating it verifies the SDK is importable; its create()
# method produces live sandbox sessions. A class with
# ``supports_sessions = False`` (gcp_batch) only runs detached jobs.
BACKENDS: dict[str, type] = {
    "daytona": DaytonaClient,
    "tensorlake": TensorlakeClient,
    "modal": ModalClient,
    "e2b": E2BClient,
    "novita": NovitaClient,
    "docker": DockerClient,
    "local": LocalClient,
    "monty": MontyClient,
    "ray": RayClient,
    "runpod": RunpodClient,
    "safehouse": SafehouseClient,
    "boxd": BoxdClient,
    "maritime": MaritimeClient,
    "gcp_batch": GcpBatchClient,
    "google_cloud_run": GoogleCloudRunClient,
    "kubernetes": KubernetesClient,
    "vercel": VercelClient,
    "fly_sprites": FlySpritesClient,
}

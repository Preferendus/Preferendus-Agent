"""Azure Blob + Table Storage backed prompt provider.

Blob Storage holds the template files; Table Storage holds prompt metadata
and per-environment deployment mappings.

Blob container (``prompts``)::

    prompts/
    └── {prompt_name}/
        └── versions/
            ├── v1.0.0.jinja2
            ├── v1.1.0.jinja2
            └── v2.0.0.jinja2

Table ``PromptMetadata`` — PartitionKey = PromptName, RowKey = Version::

    {
        "PartitionKey": "preferendus",
        "RowKey":        "v2.0.0",
        "Description":   "preferendus information",
        "Owner":         "PFM",
        "Status":        "active",        # active | archived | deprecated
        "Model":         "gpt-4o",
        "CreatedBy":     "user",
        "CreatedDate":   "2026-08-10",
        "Notes":         "Improved layer extraction.",
        "Tags":          "preferendus,extraction,pdf"
    }

Table ``PromptDeployments`` — PartitionKey = PromptName, RowKey = Environment::

    {
        "PartitionKey": "preferendus_extraction",
        "RowKey":        "production",
        "Version":       "v2.0.0"
    }

Install Azure dependencies before using this provider::

    uv add azure-storage-blob azure-data-tables azure-identity

Authentication priority
-----------------------
1. ``connection_string`` argument (or ``AZURE_STORAGE_CONNECTION_STRING`` env var)
2. ``credential`` argument (any ``azure.core.credentials.TokenCredential``)
3. ``DefaultAzureCredential`` — covers managed identity, VS Code, Azure CLI, etc.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from typing import TYPE_CHECKING, Any

from .._exceptions import PromptNotFoundError, PromptValidationError, VersionNotFoundError
from .._models import PromptMetadata, PromptVersion
from .base import PromptProvider

if TYPE_CHECKING:
    # Imported lazily so the Azure SDK is not required at import time.
    from azure.core.credentials import TokenCredential
    from azure.data.tables import TableClient, TableServiceClient
    from azure.data.tables.aio import TableServiceClient as AsyncTableServiceClient
    from azure.storage.blob import BlobServiceClient, ContainerClient
    from azure.storage.blob.aio import BlobServiceClient as AsyncBlobServiceClient

logger = logging.getLogger("prompt_registry.providers.azure")

_BLOB_CONTAINER = "prompts"
_TABLE_METADATA = "PromptMetadata"
_TABLE_DEPLOYMENTS = "PromptDeployments"


class AzurePromptProvider(PromptProvider):
    """Azure-backed prompt provider.

    All Azure SDK imports are deferred to method bodies so this class can
    be imported without the Azure SDK installed.  An ``ImportError`` will
    only be raised when the provider is first *used*.

    Args:
        account_url: Azure Storage account URL, e.g.
                     ``https://mystorage.blob.core.windows.net``.
                     Falls back to ``AZURE_STORAGE_ACCOUNT_URL`` env var.
        connection_string: Full Azure Storage connection string.  Takes
                           precedence over ``account_url`` + credential.
                           Falls back to ``AZURE_STORAGE_CONNECTION_STRING``.
        credential: A ``TokenCredential`` to use instead of
                    ``DefaultAzureCredential``.  Inject a mock here for tests.
        environment: Default deployment environment used by
                     :meth:`resolve_version` (e.g. ``"production"``).
    """

    def __init__(
        self,
        account_url: str | None = None,
        *,
        connection_string: str | None = None,
        credential: Any | None = None,
        environment: str = "production",
    ) -> None:
        self._connection_string = (
            connection_string or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        )
        self._account_url = account_url or os.environ.get("AZURE_STORAGE_ACCOUNT_URL")
        self._credential = credential
        self._environment = environment

        if not self._connection_string and not self._account_url:
            raise ValueError(
                "Provide 'account_url' or 'connection_string', or set "
                "AZURE_STORAGE_ACCOUNT_URL / AZURE_STORAGE_CONNECTION_STRING."
            )

        logger.debug(
            "AzurePromptProvider initialised",
            extra={"account_url": self._account_url, "environment": environment},
        )

    # -- identity ------------------------------------------------------------

    @property
    def provider_name(self) -> str:
        return "azure"

    # ------------------------------------------------------------------
    # Sync API
    # ------------------------------------------------------------------

    def list_prompts(self) -> list[str]:
        """List prompt names from top-level virtual directories in the blob container."""
        container: ContainerClient = (
            self._blob_client().get_container_client(_BLOB_CONTAINER)
        )
        return sorted(
            {
                blob.name.split("/")[0]
                for blob in container.list_blobs()
                if "/" in blob.name
            }
        )

    def get_metadata(self, prompt_name: str) -> PromptMetadata:
        """Read all version rows for *prompt_name* from the ``PromptMetadata`` table."""
        table: TableClient = self._table_client().get_table_client(_TABLE_METADATA)
        # Azure Table Storage OData filter — sanitise prompt_name in production
        entities = list(table.query_entities(f"PartitionKey eq '{prompt_name}'"))
        if not entities:
            raise PromptNotFoundError(prompt_name, self.provider_name)
        return self._map_entities_to_metadata(prompt_name, entities)

    def load_template(self, prompt_name: str, version: str) -> str:
        """Download a Jinja2 template blob from Azure Blob Storage."""
        blob_path = f"{prompt_name}/versions/{version}.jinja2"
        container: ContainerClient = (
            self._blob_client().get_container_client(_BLOB_CONTAINER)
        )
        try:
            return container.download_blob(blob_path).readall().decode("utf-8")
        except Exception as exc:
            if "ResourceNotFound" in type(exc).__name__:
                available = [v.version for v in self.get_metadata(prompt_name).versions]
                raise VersionNotFoundError(prompt_name, version, available) from exc
            raise

    def resolve_version(self, prompt_name: str, environment: str) -> str:
        """Look up the deployed version in the ``PromptDeployments`` table.
        """
        table: TableClient = self._table_client().get_table_client(_TABLE_DEPLOYMENTS)
        try:
            entity = table.get_entity(partition_key=prompt_name, row_key=environment)
            return str(entity["Version"])
        except Exception as exc:
            if "ResourceNotFound" in type(exc).__name__:
                raise PromptValidationError(
                    prompt_name,
                    f"No deployment mapping found for environment '{environment}' in {_TABLE_DEPLOYMENTS}.",
                )
            raise

    # ------------------------------------------------------------------
    # Native async API — overrides base-class to_thread defaults
    # ------------------------------------------------------------------

    async def alist_prompts(self) -> list[str]:
        """List prompt names using the async Azure Blob SDK."""
        async with self._async_blob_client() as client:
            container = client.get_container_client(_BLOB_CONTAINER)
            return sorted(
                {
                    blob["name"].split("/")[0]
                    async for blob in container.list_blobs()
                    if "/" in blob["name"]
                }
            )

    async def aget_metadata(self, prompt_name: str) -> PromptMetadata:
        """Read metadata from Table Storage using the async Azure SDK."""
        async with self._async_table_client() as client:
            table = client.get_table_client(_TABLE_METADATA)
            entities = [
                e async for e in table.query_entities(f"PartitionKey eq '{prompt_name}'")
            ]
        if not entities:
            raise PromptNotFoundError(prompt_name, self.provider_name)
        return self._map_entities_to_metadata(prompt_name, entities)

    async def aload_template(self, prompt_name: str, version: str) -> str:
        """Download a template blob using the async Azure SDK."""
        blob_path = f"{prompt_name}/versions/{version}.jinja2"
        async with self._async_blob_client() as client:
            container = client.get_container_client(_BLOB_CONTAINER)
            try:
                stream = await container.download_blob(blob_path)
                return (await stream.readall()).decode("utf-8")
            except Exception as exc:
                if "ResourceNotFound" in type(exc).__name__:
                    available = [
                        v.version for v in (await self.aget_metadata(prompt_name)).versions
                    ]
                    raise VersionNotFoundError(prompt_name, version, available) from exc
                raise

    async def aresolve_version(self, prompt_name: str, environment: str) -> str:
        """Resolve deployment version using the async Azure SDK."""
        async with self._async_table_client() as client:
            table = client.get_table_client(_TABLE_DEPLOYMENTS)
            try:
                entity = await table.get_entity(
                    partition_key=prompt_name, row_key=environment
                )
                return str(entity["Version"])
            except Exception as exc:
                if "ResourceNotFound" in type(exc).__name__:
                    raise PromptValidationError(
                        prompt_name,
                        f"No deployment mapping found for environment '{environment}' in {_TABLE_DEPLOYMENTS}.",
                    )
                raise

    # ------------------------------------------------------------------
    # Client factory helpers
    # ------------------------------------------------------------------

    def _credential_or_default(self) -> Any:
        if self._credential is not None:
            return self._credential
        from azure.identity import DefaultAzureCredential

        return DefaultAzureCredential()

    def _blob_client(self) -> BlobServiceClient:
        from azure.storage.blob import BlobServiceClient

        if self._connection_string:
            return BlobServiceClient.from_connection_string(self._connection_string)
        return BlobServiceClient(self._account_url, credential=self._credential_or_default())

    def _table_client(self) -> TableServiceClient:
        from azure.data.tables import TableServiceClient

        if self._connection_string:
            return TableServiceClient.from_connection_string(self._connection_string)
        # Table Storage uses a different endpoint suffix than Blob Storage.
        table_url = (self._account_url or "").replace(
            ".blob.core.windows.net", ".table.core.windows.net"
        )
        return TableServiceClient(table_url, credential=self._credential_or_default())

    def _async_blob_client(self) -> AsyncBlobServiceClient:
        from azure.storage.blob.aio import BlobServiceClient

        if self._connection_string:
            return BlobServiceClient.from_connection_string(self._connection_string)
        return BlobServiceClient(self._account_url, credential=self._credential_or_default())

    def _async_table_client(self) -> AsyncTableServiceClient:
        from azure.data.tables.aio import TableServiceClient

        if self._connection_string:
            return TableServiceClient.from_connection_string(self._connection_string)
        table_url = (self._account_url or "").replace(
            ".blob.core.windows.net", ".table.core.windows.net"
        )
        return TableServiceClient(table_url, credential=self._credential_or_default())

    # ------------------------------------------------------------------
    # Data mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _map_entities_to_metadata(
        prompt_name: str, entities: list[dict[str, Any]]
    ) -> PromptMetadata:
        """Map a list of Table Storage entity dicts to :class:`PromptMetadata`."""
        versions = tuple(
            PromptVersion(
                version=str(e["RowKey"]),
                status=str(e.get("Status", "unknown")).lower(),
                notes=str(e.get("Notes", "")),
            )
            for e in sorted(entities, key=lambda x: str(x["RowKey"]))
        )

        # The entity with Status="active" carries the canonical metadata.
        active_entity = next(
            (e for e in entities if str(e.get("Status", "")).lower() == "active"),
            entities[-1],
        )

        tags_raw = str(active_entity.get("Tags", ""))
        tags = tuple(t.strip() for t in tags_raw.split(",") if t.strip())

        created_raw = active_entity.get("CreatedDate")
        try:
            created_at: date | None = (
                date.fromisoformat(str(created_raw)) if created_raw else None
            )
        except ValueError:
            created_at = None

        return PromptMetadata(
            name=prompt_name,
            description=str(active_entity.get("Description", "")),
            owner=str(active_entity.get("Owner", "")),
            tags=tags,
            created_at=created_at,
            versions=versions,
            model=str(active_entity["Model"]) if active_entity.get("Model") else None,
            created_by=str(active_entity["CreatedBy"]) if active_entity.get("CreatedBy") else None,
            # environments populated from PromptDeployments table by the caller
            environments={},
        )

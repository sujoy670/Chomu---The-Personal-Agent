"""Cross-platform background service manager interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ServiceStatus:
    installed: bool
    active: bool
    backend: str
    detail: str


class ServiceManager(ABC):
    """OS-independent background auto-start service contract."""

    @abstractmethod
    def install(self) -> str:
        """Install and enable auto-start at user login."""

    @abstractmethod
    def uninstall(self) -> str:
        """Disable and remove the background service."""

    @abstractmethod
    def start(self) -> str:
        """Start the background service immediately."""

    @abstractmethod
    def stop(self) -> str:
        """Stop the running service gracefully."""

    @abstractmethod
    def status(self) -> ServiceStatus:
        """Return installation and active runtime state."""

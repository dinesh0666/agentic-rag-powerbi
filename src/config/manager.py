"""Configuration management for PowerBI Agentic RAG."""

import os
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field


class PowerBIConfig(BaseModel):
    """Power BI workspace + dataset coordinates."""
    workspace_id: str = Field(default_factory=lambda: os.getenv("POWERBI_WORKSPACE_ID", ""))
    dataset_id: str = Field(default_factory=lambda: os.getenv("POWERBI_DATASET_ID", ""))


class VisualizationConfig(BaseModel):
    default_chart_type: str = "bar"
    color_scheme: str = "plotly"
    enable_interactive: bool = True


class ClientConfig(BaseModel):
    """Top-level config loaded from a YAML file."""
    client_name: str
    powerbi: PowerBIConfig = Field(default_factory=PowerBIConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    custom_instructions: Optional[str] = None
    domain_context: Optional[str] = None


class ConfigManager:
    """Load and expose YAML client configurations for the PowerBI RAG agent."""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or os.getenv(
            "CONFIG_PATH", "./configs/client_config.yaml"
        )
        self.config: Optional[ClientConfig] = None
        if os.path.exists(self.config_path):
            self.load_config()

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------

    def load_config(self, config_path: Optional[str] = None) -> ClientConfig:
        path = config_path or self.config_path
        with open(path) as f:
            raw = yaml.safe_load(f)

        # Support both flat and nested "client" key for convenience
        if "client" in raw and isinstance(raw["client"], dict):
            client_block = raw.pop("client")
            raw.setdefault("client_name", client_block.get("name", ""))
            raw.setdefault("domain_context", client_block.get("domain", ""))

        # Map "powerbi" block
        if "powerbi" in raw and isinstance(raw["powerbi"], dict):
            pbi = raw["powerbi"]
            raw["powerbi"] = {
                "workspace_id": pbi.get("workspace_id", ""),
                "dataset_id": pbi.get("dataset_id", ""),
            }

        # Discard legacy business_calculations key — Power BI measures are
        # auto-discovered via $SYSTEM.TMSCHEMA_MEASURES DMV queries.
        raw.pop("business_calculations", None)

        self.config = ClientConfig(**raw)
        return self.config

    def save_config(self, config: ClientConfig, config_path: Optional[str] = None):
        path = config_path or self.config_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(config.model_dump(), f, default_flow_style=False)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_domain_context(self) -> str:
        if not self.config:
            return ""
        parts = []
        if self.config.client_name:
            parts.append(f"Client: {self.config.client_name}")
        if self.config.domain_context:
            parts.append(f"Domain: {self.config.domain_context}")
        if self.config.custom_instructions:
            parts.append(f"Instructions: {self.config.custom_instructions}")
        return "\n".join(parts)

    def get_powerbi_config(self) -> Optional[PowerBIConfig]:
        return self.config.powerbi if self.config else None



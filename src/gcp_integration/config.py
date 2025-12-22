"""GCP Configuration Management.

Extends the existing config module with GCP-specific settings.
"""

import yaml
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class GCPConfig:
    """GCP integration configuration."""
    
    # Authentication
    auth_type: str = "service_account"  # "oauth" or "service_account"
    client_secrets_file: Optional[str] = None
    service_account_file: Optional[str] = None
    project_id: Optional[str] = None
    
    # Region and zone
    default_region: str = "us-central1"
    default_zone: str = "us-central1-a"
    
    # Storage
    storage_bucket: Optional[str] = None
    
    # VM defaults
    vm_defaults: Dict[str, Any] = field(default_factory=dict)
    
    # Training settings
    default_timeout_hours: int = 24
    max_retries: int = 3
    startup_script: Optional[str] = None
    results_path: str = "training_results"
    
    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    api_reload: bool = False
    cors_origins: list = field(default_factory=lambda: ["http://localhost:8501"])
    session_timeout: int = 3600


def load_gcp_config(config_path: str = "configs/gcp_config.yaml") -> GCPConfig:
    """Load GCP configuration from YAML file.
    
    Args:
        config_path: Path to GCP config file
        
    Returns:
        GCP configuration object
    """
    try:
        with open(config_path, 'r') as f:
            data = yaml.safe_load(f)
        
        gcp_data = data.get('gcp', {})
        vm_defaults = data.get('vm_defaults', {})
        training_data = data.get('training', {})
        api_data = data.get('api', {})
        
        config = GCPConfig(
            auth_type=gcp_data.get('auth_type', 'service_account'),
            client_secrets_file=gcp_data.get('client_secrets_file'),
            service_account_file=gcp_data.get('service_account_file'),
            project_id=gcp_data.get('project_id'),
            default_region=gcp_data.get('default_region', 'us-central1'),
            default_zone=gcp_data.get('default_zone', 'us-central1-a'),
            storage_bucket=gcp_data.get('storage_bucket'),
            vm_defaults=vm_defaults,
            default_timeout_hours=training_data.get('default_timeout_hours', 24),
            max_retries=training_data.get('max_retries', 3),
            startup_script=training_data.get('startup_script'),
            results_path=training_data.get('results_path', 'training_results'),
            api_host=api_data.get('host', '0.0.0.0'),
            api_port=api_data.get('port', 8000),
            api_workers=api_data.get('workers', 4),
            api_reload=api_data.get('reload', False),
            cors_origins=api_data.get('cors_origins', ['http://localhost:8501']),
            session_timeout=api_data.get('session_timeout', 3600),
        )
        
        logger.info(f"Loaded GCP configuration from {config_path}")
        return config
        
    except FileNotFoundError:
        logger.warning(f"GCP config file not found: {config_path}, using defaults")
        return GCPConfig()
    except Exception as e:
        logger.error(f"Failed to load GCP config: {e}")
        return GCPConfig()


def save_gcp_config(config: GCPConfig, config_path: str = "configs/gcp_config.yaml"):
    """Save GCP configuration to YAML file.
    
    Args:
        config: GCP configuration object
        config_path: Path to save config file
    """
    try:
        config_dir = Path(config_path).parent
        config_dir.mkdir(parents=True, exist_ok=True)
        
        data = {
            'gcp': {
                'auth_type': config.auth_type,
                'client_secrets_file': config.client_secrets_file,
                'service_account_file': config.service_account_file,
                'project_id': config.project_id,
                'default_region': config.default_region,
                'default_zone': config.default_zone,
                'storage_bucket': config.storage_bucket,
            },
            'vm_defaults': config.vm_defaults,
            'training': {
                'default_timeout_hours': config.default_timeout_hours,
                'max_retries': config.max_retries,
                'startup_script': config.startup_script,
                'results_path': config.results_path,
            },
            'api': {
                'host': config.api_host,
                'port': config.api_port,
                'workers': config.api_workers,
                'reload': config.api_reload,
                'cors_origins': config.cors_origins,
                'session_timeout': config.session_timeout,
            },
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, indent=2)
        
        logger.info(f"Saved GCP configuration to {config_path}")
        
    except Exception as e:
        logger.error(f"Failed to save GCP config: {e}")
        raise

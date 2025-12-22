"""Example: Launch GCP Backend API Server.

This script starts the FastAPI backend server for GCP integration.
"""

import logging
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.gcp_integration.config import load_gcp_config
from src.utils.logging import setup_logging


def main():
    """Main function to launch the API server."""
    parser = argparse.ArgumentParser(
        description="Launch GCP Backend API Server"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gcp_config.yaml",
        help="Path to GCP configuration file"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host to bind the server to (overrides config)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to bind the server to (overrides config)"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(log_level="INFO")
    logger = logging.getLogger(__name__)
    
    # Load GCP config
    gcp_config = load_gcp_config(args.config)
    
    # Override with command line args
    host = args.host or gcp_config.api_host
    port = args.port or gcp_config.api_port
    reload = args.reload or gcp_config.api_reload
    
    logger.info("Starting GCP Backend API Server")
    logger.info(f"Host: {host}")
    logger.info(f"Port: {port}")
    logger.info(f"Reload: {reload}")
    
    # Import and run server
    try:
        import uvicorn
        from src.backend.app import app
        
        uvicorn.run(
            app,
            host=host,
            port=port,
            reload=reload,
            log_level="info"
        )
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

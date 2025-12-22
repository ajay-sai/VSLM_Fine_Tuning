#!/usr/bin/env python3
"""Integration Test for GCP Backend.

This script tests the basic functionality of the GCP integration without
requiring actual GCP credentials.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.gcp_integration.config import GCPConfig, save_gcp_config, load_gcp_config
from src.gcp_integration.resource_manager import VMConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_config_management():
    """Test GCP configuration management."""
    logger.info("Testing GCP configuration management...")
    
    # Create a test config
    config = GCPConfig(
        project_id="test-project-123",
        default_zone="us-west1-a",
        storage_bucket="test-bucket",
    )
    
    # Test saving (to temp location)
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        config_path = f.name
    
    try:
        save_gcp_config(config, config_path)
        logger.info(f"✅ Config saved to {config_path}")
        
        # Test loading
        loaded_config = load_gcp_config(config_path)
        assert loaded_config.project_id == "test-project-123"
        assert loaded_config.default_zone == "us-west1-a"
        logger.info("✅ Config loaded successfully")
        
    finally:
        Path(config_path).unlink()
    
    logger.info("✅ Configuration management test passed")


def test_vm_config():
    """Test VM configuration."""
    logger.info("Testing VM configuration...")
    
    # Create a basic CPU config
    cpu_config = VMConfig(
        name="test-cpu-vm",
        machine_type="n1-standard-4",
        zone="us-central1-a",
        project_id="test-project",
        disk_size_gb=100,
    )
    
    assert cpu_config.name == "test-cpu-vm"
    assert cpu_config.gpu_count == 0
    logger.info("✅ CPU VM config created")
    
    # Create a GPU config
    gpu_config = VMConfig(
        name="test-gpu-vm",
        machine_type="n1-standard-4",
        zone="us-central1-a",
        project_id="test-project",
        gpu_type="nvidia-tesla-t4",
        gpu_count=1,
        preemptible=True,
    )
    
    assert gpu_config.gpu_type == "nvidia-tesla-t4"
    assert gpu_config.preemptible is True
    logger.info("✅ GPU VM config created")
    
    logger.info("✅ VM configuration test passed")


def test_cost_estimation():
    """Test cost estimation (without actual GCP connection)."""
    logger.info("Testing cost estimation...")
    
    # We can test the cost estimation logic without real credentials
    from unittest.mock import MagicMock
    from src.gcp_integration.resource_manager import GCPResourceManager
    
    # Create resource manager with mock credentials
    mock_creds = MagicMock()
    rm = GCPResourceManager(mock_creds, "test-project")
    
    # Test basic VM cost
    config = VMConfig(
        name="test-vm",
        machine_type="n1-standard-4",
        zone="us-central1-a",
        project_id="test-project",
        disk_size_gb=100,
    )
    
    cost = rm.estimate_cost(config, hours=8.0)
    
    logger.info(f"  8-hour cost estimate: ${cost['total_cost']:.2f}")
    logger.info(f"    Base: ${cost['base_cost']:.2f}")
    logger.info(f"    GPU: ${cost['gpu_cost']:.2f}")
    logger.info(f"    Storage: ${cost['storage_cost']:.2f}")
    
    assert cost['total_cost'] > 0
    assert cost['base_cost'] > 0
    logger.info("✅ Basic VM cost estimation works")
    
    # Test GPU VM cost
    gpu_config = VMConfig(
        name="test-vm",
        machine_type="n1-standard-4",
        zone="us-central1-a",
        project_id="test-project",
        gpu_type="nvidia-tesla-t4",
        gpu_count=1,
    )
    
    gpu_cost = rm.estimate_cost(gpu_config, hours=8.0)
    
    logger.info(f"  8-hour GPU cost estimate: ${gpu_cost['total_cost']:.2f}")
    logger.info(f"    Base: ${gpu_cost['base_cost']:.2f}")
    logger.info(f"    GPU: ${gpu_cost['gpu_cost']:.2f}")
    
    assert gpu_cost['gpu_cost'] > 0
    assert gpu_cost['total_cost'] > cost['total_cost']
    logger.info("✅ GPU VM cost estimation works")
    
    # Test preemptible savings
    preemptible_config = VMConfig(
        name="test-vm",
        machine_type="n1-standard-4",
        zone="us-central1-a",
        project_id="test-project",
        gpu_type="nvidia-tesla-t4",
        gpu_count=1,
        preemptible=True,
    )
    
    preemptible_cost = rm.estimate_cost(preemptible_config, hours=8.0)
    
    logger.info(f"  8-hour preemptible cost: ${preemptible_cost['total_cost']:.2f}")
    
    # Preemptible should be significantly cheaper
    savings_percent = ((gpu_cost['total_cost'] - preemptible_cost['total_cost']) / 
                       gpu_cost['total_cost'] * 100)
    logger.info(f"  Savings with preemptible: {savings_percent:.1f}%")
    
    assert preemptible_cost['total_cost'] < gpu_cost['total_cost']
    logger.info("✅ Preemptible cost estimation works")
    
    logger.info("✅ Cost estimation test passed")


def test_api_endpoints():
    """Test FastAPI application structure."""
    logger.info("Testing API endpoints...")
    
    from src.backend.app import app
    
    # Check routes are registered
    routes = [route.path for route in app.routes]
    
    expected_routes = [
        "/",
        "/health",
        "/auth/login",
        "/auth/logout",
        "/gcp/vms",
        "/gcp/training/submit",
        "/gcp/estimate-cost",
    ]
    
    for route in expected_routes:
        assert route in routes, f"Route {route} not found"
        logger.info(f"  ✓ {route}")
    
    logger.info("✅ API endpoints test passed")


def main():
    """Run all integration tests."""
    logger.info("=" * 60)
    logger.info("GCP Integration Test Suite")
    logger.info("=" * 60)
    
    tests = [
        ("Configuration Management", test_config_management),
        ("VM Configuration", test_vm_config),
        ("Cost Estimation", test_cost_estimation),
        ("API Endpoints", test_api_endpoints),
    ]
    
    failed = []
    
    for name, test_func in tests:
        logger.info(f"\n[TEST] {name}")
        try:
            test_func()
        except Exception as e:
            logger.error(f"❌ {name} failed: {e}")
            failed.append(name)
            import traceback
            traceback.print_exc()
    
    logger.info("\n" + "=" * 60)
    if not failed:
        logger.info("✅ All tests passed!")
        logger.info("=" * 60)
        return 0
    else:
        logger.error(f"❌ {len(failed)} test(s) failed:")
        for name in failed:
            logger.error(f"  - {name}")
        logger.info("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())

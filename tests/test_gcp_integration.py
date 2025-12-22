"""Tests for GCP integration modules."""

import pytest
import tempfile
import os
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

# Test imports
from src.gcp_integration.auth import GCPAuthenticator
from src.gcp_integration.resource_manager import (
    GCPResourceManager,
    VMConfig,
    MachineType,
    GPUType,
)
from src.gcp_integration.training_orchestrator import (
    GCPTrainingOrchestrator,
    TrainingJobConfig,
)
from src.gcp_integration.config import GCPConfig, load_gcp_config, save_gcp_config


class TestGCPAuthenticator:
    """Tests for GCPAuthenticator."""
    
    def test_init(self):
        """Test authenticator initialization."""
        auth = GCPAuthenticator(
            service_account_file="test_key.json",
            credentials_dir=".test_credentials"
        )
        assert auth.service_account_file == "test_key.json"
        assert auth.credentials_dir.name == ".test_credentials"
    
    def test_authenticate_with_service_account_missing_file(self):
        """Test authentication fails with missing service account file."""
        auth = GCPAuthenticator(service_account_file="nonexistent.json")
        
        with pytest.raises(ValueError, match="Service account file not found"):
            auth.authenticate_with_service_account()
    
    def test_is_authenticated_false_initially(self):
        """Test is_authenticated returns False initially."""
        auth = GCPAuthenticator()
        assert auth.is_authenticated() is False
    
    def test_logout(self):
        """Test logout clears credentials."""
        with tempfile.TemporaryDirectory() as tmpdir:
            auth = GCPAuthenticator(credentials_dir=tmpdir)
            
            # Create a fake token file
            token_file = Path(tmpdir) / "token.json"
            token_file.write_text("{}")
            
            auth.logout()
            
            assert not token_file.exists()
            assert auth.get_credentials() is None
    
    @patch('src.gcp_integration.auth.service_account.Credentials.from_service_account_file')
    def test_authenticate_with_service_account_success(self, mock_from_file):
        """Test successful service account authentication."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a fake service account file
            sa_file = Path(tmpdir) / "service_account.json"
            sa_data = {
                "type": "service_account",
                "project_id": "test-project",
                "private_key": "fake-key",
                "client_email": "test@test.iam.gserviceaccount.com"
            }
            with open(sa_file, 'w') as f:
                json.dump(sa_data, f)
            
            # Mock credentials
            mock_creds = MagicMock()
            mock_from_file.return_value = mock_creds
            
            auth = GCPAuthenticator(service_account_file=str(sa_file))
            creds = auth.authenticate_with_service_account()
            
            assert creds == mock_creds
            mock_from_file.assert_called_once()
    
    def test_get_project_id_from_service_account(self):
        """Test extracting project ID from service account file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sa_file = Path(tmpdir) / "service_account.json"
            sa_data = {
                "type": "service_account",
                "project_id": "test-project-123",
                "private_key": "fake-key"
            }
            with open(sa_file, 'w') as f:
                json.dump(sa_data, f)
            
            auth = GCPAuthenticator(service_account_file=str(sa_file))
            project_id = auth.get_project_id()
            
            assert project_id == "test-project-123"


class TestGCPResourceManager:
    """Tests for GCPResourceManager."""
    
    def test_init(self):
        """Test resource manager initialization."""
        mock_creds = MagicMock()
        rm = GCPResourceManager(mock_creds, "test-project")
        
        assert rm.project_id == "test-project"
        assert rm.credentials == mock_creds
    
    def test_estimate_cost_basic(self):
        """Test cost estimation for basic VM."""
        mock_creds = MagicMock()
        rm = GCPResourceManager(mock_creds, "test-project")
        
        config = VMConfig(
            name="test-vm",
            machine_type="n1-standard-4",
            zone="us-central1-a",
            project_id="test-project",
            disk_size_gb=100,
        )
        
        cost = rm.estimate_cost(config, hours=1.0)
        
        assert "total_cost" in cost
        assert "base_cost" in cost
        assert "gpu_cost" in cost
        assert "storage_cost" in cost
        assert cost["total_cost"] > 0
    
    def test_estimate_cost_with_gpu(self):
        """Test cost estimation with GPU."""
        mock_creds = MagicMock()
        rm = GCPResourceManager(mock_creds, "test-project")
        
        config = VMConfig(
            name="test-vm",
            machine_type="n1-standard-4",
            zone="us-central1-a",
            project_id="test-project",
            gpu_type="nvidia-tesla-t4",
            gpu_count=1,
        )
        
        cost = rm.estimate_cost(config, hours=1.0)
        
        assert cost["gpu_cost"] > 0
        assert cost["total_cost"] > cost["base_cost"]
    
    def test_estimate_cost_preemptible(self):
        """Test cost estimation for preemptible instance."""
        mock_creds = MagicMock()
        rm = GCPResourceManager(mock_creds, "test-project")
        
        config_regular = VMConfig(
            name="test-vm",
            machine_type="n1-standard-4",
            zone="us-central1-a",
            project_id="test-project",
            preemptible=False,
        )
        
        config_preemptible = VMConfig(
            name="test-vm",
            machine_type="n1-standard-4",
            zone="us-central1-a",
            project_id="test-project",
            preemptible=True,
        )
        
        cost_regular = rm.estimate_cost(config_regular, hours=1.0)
        cost_preemptible = rm.estimate_cost(config_preemptible, hours=1.0)
        
        # Preemptible should be significantly cheaper
        assert cost_preemptible["total_cost"] < cost_regular["total_cost"]


class TestGCPTrainingOrchestrator:
    """Tests for GCPTrainingOrchestrator."""
    
    @patch('src.gcp_integration.training_orchestrator.storage.Client')
    def test_init(self, mock_storage_client):
        """Test orchestrator initialization."""
        mock_creds = MagicMock()
        orchestrator = GCPTrainingOrchestrator(
            mock_creds,
            "test-project",
            default_bucket="test-bucket"
        )
        
        assert orchestrator.project_id == "test-project"
        assert orchestrator.default_bucket == "test-bucket"
    
    @patch('src.gcp_integration.training_orchestrator.storage.Client')
    def test_generate_training_command_lora(self, mock_storage_client):
        """Test training command generation for LoRA."""
        mock_creds = MagicMock()
        orchestrator = GCPTrainingOrchestrator(mock_creds, "test-project")
        
        config = TrainingJobConfig(
            job_id="test-job-001",
            vm_name="test-vm",
            zone="us-central1-a",
            config_path="config.yaml",
            output_dir="/output",
            method="lora",
        )
        
        command = orchestrator._generate_training_command(config)
        
        assert "train_lora.py" in command
        assert "config.yaml" in command
        assert "--output-dir /output" in command
    
    @patch('src.gcp_integration.training_orchestrator.storage.Client')
    def test_generate_training_command_unsloth(self, mock_storage_client):
        """Test training command generation for Unsloth."""
        mock_creds = MagicMock()
        orchestrator = GCPTrainingOrchestrator(mock_creds, "test-project")
        
        config = TrainingJobConfig(
            job_id="test-job-002",
            vm_name="test-vm",
            zone="us-central1-a",
            config_path="config.yaml",
            output_dir="/output",
            method="unsloth",
        )
        
        command = orchestrator._generate_training_command(config)
        
        assert "train_unsloth.py" in command
    
    @patch('src.gcp_integration.training_orchestrator.storage.Client')
    def test_submit_training_job(self, mock_storage_client):
        """Test training job submission."""
        mock_creds = MagicMock()
        orchestrator = GCPTrainingOrchestrator(mock_creds, "test-project")
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("test: config")
            config_path = f.name
        
        try:
            config = TrainingJobConfig(
                job_id="test-job-003",
                vm_name="test-vm",
                zone="us-central1-a",
                config_path=config_path,
                output_dir="/output",
                method="lora",
            )
            
            result = orchestrator.submit_training_job(config)
            
            assert result["job_id"] == "test-job-003"
            assert result["status"] == "SUBMITTED"
            assert "command" in result
        finally:
            os.unlink(config_path)
    
    @patch('src.gcp_integration.training_orchestrator.storage.Client')
    def test_get_job_status_not_found(self, mock_storage_client):
        """Test getting status for non-existent job."""
        mock_creds = MagicMock()
        orchestrator = GCPTrainingOrchestrator(mock_creds, "test-project")
        
        status = orchestrator.get_job_status("nonexistent-job")
        
        assert status["status"] == "NOT_FOUND"
    
    @patch('src.gcp_integration.training_orchestrator.storage.Client')
    def test_list_jobs(self, mock_storage_client):
        """Test listing all jobs."""
        mock_creds = MagicMock()
        orchestrator = GCPTrainingOrchestrator(mock_creds, "test-project")
        
        # Initially empty
        jobs = orchestrator.list_jobs()
        assert len(jobs) == 0


class TestGCPConfig:
    """Tests for GCP configuration."""
    
    def test_gcp_config_defaults(self):
        """Test GCPConfig default values."""
        config = GCPConfig()
        
        assert config.auth_type == "service_account"
        assert config.default_zone == "us-central1-a"
        assert config.api_port == 8000
        assert config.max_retries == 3
    
    def test_save_and_load_gcp_config(self):
        """Test saving and loading GCP config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, "gcp_config.yaml")
            
            # Create config
            config = GCPConfig(
                project_id="test-project-123",
                default_zone="us-west1-a",
                storage_bucket="test-bucket",
            )
            
            # Save
            save_gcp_config(config, config_path)
            assert os.path.exists(config_path)
            
            # Load
            loaded_config = load_gcp_config(config_path)
            
            assert loaded_config.project_id == "test-project-123"
            assert loaded_config.default_zone == "us-west1-a"
            assert loaded_config.storage_bucket == "test-bucket"
    
    def test_load_gcp_config_missing_file(self):
        """Test loading config from non-existent file returns defaults."""
        config = load_gcp_config("nonexistent_config.yaml")
        
        # Should return default config without raising error
        assert isinstance(config, GCPConfig)
        assert config.auth_type == "service_account"


class TestEnums:
    """Tests for enum types."""
    
    def test_machine_type_enum(self):
        """Test MachineType enum."""
        assert MachineType.N1_STANDARD_4.value == "n1-standard-4"
        assert MachineType.N2_HIGHMEM_8.value == "n2-highmem-8"
    
    def test_gpu_type_enum(self):
        """Test GPUType enum."""
        assert GPUType.NVIDIA_TESLA_T4.value == "nvidia-tesla-t4"
        assert GPUType.NVIDIA_A100.value == "nvidia-a100-80gb"


class TestVMConfig:
    """Tests for VMConfig dataclass."""
    
    def test_vm_config_creation(self):
        """Test creating VMConfig."""
        config = VMConfig(
            name="test-vm",
            machine_type="n1-standard-4",
            zone="us-central1-a",
            project_id="test-project",
            disk_size_gb=200,
            gpu_type="nvidia-tesla-t4",
            gpu_count=2,
            preemptible=True,
        )
        
        assert config.name == "test-vm"
        assert config.machine_type == "n1-standard-4"
        assert config.zone == "us-central1-a"
        assert config.disk_size_gb == 200
        assert config.gpu_type == "nvidia-tesla-t4"
        assert config.gpu_count == 2
        assert config.preemptible is True
    
    def test_vm_config_defaults(self):
        """Test VMConfig default values."""
        config = VMConfig(
            name="test-vm",
            machine_type="n1-standard-4",
            zone="us-central1-a",
            project_id="test-project",
        )
        
        assert config.disk_size_gb == 100
        assert config.gpu_type is None
        assert config.gpu_count == 0
        assert config.preemptible is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

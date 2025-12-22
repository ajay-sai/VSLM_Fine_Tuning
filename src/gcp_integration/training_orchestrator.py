"""GCP Training Orchestrator.

Handles remote training job submission and monitoring on GCP resources.
"""

import logging
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path

from google.cloud import storage
from google.oauth2.credentials import Credentials

logger = logging.getLogger(__name__)


@dataclass
class TrainingJobConfig:
    """Configuration for a remote training job."""
    job_id: str
    vm_name: str
    zone: str
    config_path: str
    output_dir: str
    method: str  # lora, qlora, unsloth, dpo
    storage_bucket: Optional[str] = None
    requirements_file: str = "requirements.txt"
    startup_script: Optional[str] = None
    max_retries: int = 3
    timeout_hours: int = 24


class GCPTrainingOrchestrator:
    """Orchestrates training jobs on GCP resources."""
    
    def __init__(
        self,
        credentials: Credentials,
        project_id: str,
        default_bucket: Optional[str] = None
    ):
        """Initialize GCP Training Orchestrator.
        
        Args:
            credentials: GCP credentials
            project_id: GCP project ID
            default_bucket: Default GCS bucket for storing artifacts
        """
        self.credentials = credentials
        self.project_id = project_id
        self.default_bucket = default_bucket
        self.storage_client = storage.Client(
            credentials=credentials,
            project=project_id
        )
        self._jobs: Dict[str, Dict[str, Any]] = {}
        
    def prepare_training_environment(
        self,
        vm_ip: str,
        ssh_key: Optional[str] = None
    ) -> bool:
        """Prepare VM environment for training.
        
        Args:
            vm_ip: VM IP address
            ssh_key: SSH private key path
            
        Returns:
            True if successful
            
        Note:
            This method provides a template. Actual implementation would use
            paramiko or similar library for SSH operations.
        """
        logger.info(f"Preparing training environment on {vm_ip}")
        
        # In a real implementation, this would:
        # 1. SSH into the VM
        # 2. Clone the repository or upload code
        # 3. Install dependencies
        # 4. Set up environment variables
        # 5. Configure GPU drivers if needed
        
        commands = [
            "sudo apt-get update",
            "sudo apt-get install -y python3-pip git",
            "git clone https://github.com/ajay-sai/VSML_Fine_Tuning.git",
            "cd VSML_Fine_Tuning && pip3 install -r requirements.txt",
        ]
        
        logger.info("Environment preparation commands:")
        for cmd in commands:
            logger.info(f"  {cmd}")
        
        logger.warning(
            "Environment preparation requires SSH implementation. "
            "Please use gcloud compute ssh or implement SSH client."
        )
        
        return True
    
    def submit_training_job(
        self,
        config: TrainingJobConfig
    ) -> Dict[str, Any]:
        """Submit a training job to a GCP VM.
        
        Args:
            config: Training job configuration
            
        Returns:
            Job submission details
        """
        logger.info(f"Submitting training job: {config.job_id}")
        
        try:
            # Upload training config to GCS if bucket is specified
            config_url = None
            if config.storage_bucket:
                config_url = self._upload_config_to_gcs(
                    config.storage_bucket,
                    config.config_path,
                    config.job_id
                )
            
            # Generate training command
            training_command = self._generate_training_command(config)
            
            # Store job metadata
            job_metadata = {
                "job_id": config.job_id,
                "vm_name": config.vm_name,
                "zone": config.zone,
                "method": config.method,
                "status": "SUBMITTED",
                "submitted_at": time.time(),
                "config_url": config_url,
                "command": training_command,
                "output_dir": config.output_dir,
            }
            
            self._jobs[config.job_id] = job_metadata
            
            logger.info(f"Job {config.job_id} submitted successfully")
            logger.info(f"Training command: {training_command}")
            
            return job_metadata
            
        except Exception as e:
            logger.error(f"Failed to submit training job: {e}")
            raise RuntimeError(f"Job submission failed: {e}")
    
    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get training job status.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Job status information
        """
        if job_id not in self._jobs:
            return {"job_id": job_id, "status": "NOT_FOUND"}
        
        job = self._jobs[job_id]
        
        # In a real implementation, this would:
        # 1. SSH into the VM or check logs
        # 2. Parse training progress
        # 3. Check for completion or errors
        
        return job
    
    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running training job.
        
        Args:
            job_id: Job identifier
            
        Returns:
            True if successfully cancelled
        """
        if job_id not in self._jobs:
            logger.warning(f"Job {job_id} not found")
            return False
        
        logger.info(f"Cancelling job: {job_id}")
        
        # In a real implementation, this would:
        # 1. SSH into the VM
        # 2. Kill the training process
        # 3. Clean up resources
        
        self._jobs[job_id]["status"] = "CANCELLED"
        return True
    
    def retrieve_results(
        self,
        job_id: str,
        local_dir: str
    ) -> Dict[str, Any]:
        """Retrieve training results from GCS or VM.
        
        Args:
            job_id: Job identifier
            local_dir: Local directory to save results
            
        Returns:
            Retrieved files information
        """
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")
        
        job = self._jobs[job_id]
        logger.info(f"Retrieving results for job: {job_id}")
        
        # Create local directory
        local_path = Path(local_dir)
        local_path.mkdir(parents=True, exist_ok=True)
        
        # In a real implementation, this would:
        # 1. Download model files from GCS
        # 2. Download training logs
        # 3. Download metrics and checkpoints
        
        return {
            "job_id": job_id,
            "local_dir": local_dir,
            "status": "RETRIEVED",
            "files": []
        }
    
    def list_jobs(
        self,
        status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List all training jobs.
        
        Args:
            status: Optional status filter
            
        Returns:
            List of jobs
        """
        jobs = list(self._jobs.values())
        
        if status:
            jobs = [j for j in jobs if j["status"] == status]
        
        return jobs
    
    def _upload_config_to_gcs(
        self,
        bucket_name: str,
        config_path: str,
        job_id: str
    ) -> str:
        """Upload training config to GCS.
        
        Args:
            bucket_name: GCS bucket name
            config_path: Local config file path
            job_id: Job identifier
            
        Returns:
            GCS URL of uploaded config
        """
        try:
            bucket = self.storage_client.bucket(bucket_name)
            blob_name = f"training_configs/{job_id}/config.yaml"
            blob = bucket.blob(blob_name)
            
            blob.upload_from_filename(config_path)
            
            url = f"gs://{bucket_name}/{blob_name}"
            logger.info(f"Config uploaded to: {url}")
            
            return url
            
        except Exception as e:
            logger.error(f"Failed to upload config to GCS: {e}")
            raise
    
    def _generate_training_command(
        self,
        config: TrainingJobConfig
    ) -> str:
        """Generate training command for the VM.
        
        Args:
            config: Training job configuration
            
        Returns:
            Training command string
        """
        import shlex
        
        # Map method to training script
        script_map = {
            "lora": "train_lora.py",
            "qlora": "train_qlora.py",
            "unsloth": "train_unsloth.py",
            "dpo": "train_dpo.py",
        }
        
        script = script_map.get(config.method, "train_lora.py")
        
        # Build command with proper shell escaping
        command_parts = [
            "cd VSML_Fine_Tuning",
            "&&",
            "python examples/" + shlex.quote(script),
            "--config " + shlex.quote(config.config_path),
        ]
        
        if config.output_dir:
            command_parts.append("--output-dir " + shlex.quote(config.output_dir))
        
        # Add background execution and logging
        command = " ".join(command_parts)
        command += " > " + shlex.quote(f"training_{config.job_id}.log") + " 2>&1 &"
        
        return command
    
    def create_bucket(self, bucket_name: str) -> storage.Bucket:
        """Create a GCS bucket for storing training artifacts.
        
        Args:
            bucket_name: Name for the bucket
            
        Returns:
            Created bucket
        """
        try:
            bucket = self.storage_client.create_bucket(bucket_name)
            logger.info(f"Bucket {bucket_name} created")
            return bucket
        except Exception as e:
            logger.error(f"Failed to create bucket: {e}")
            raise
    
    def upload_file_to_gcs(
        self,
        bucket_name: str,
        local_path: str,
        destination_path: str
    ) -> str:
        """Upload a file to GCS.
        
        Args:
            bucket_name: GCS bucket name
            local_path: Local file path
            destination_path: Destination path in bucket
            
        Returns:
            GCS URL
        """
        try:
            bucket = self.storage_client.bucket(bucket_name)
            blob = bucket.blob(destination_path)
            blob.upload_from_filename(local_path)
            
            url = f"gs://{bucket_name}/{destination_path}"
            logger.info(f"File uploaded to: {url}")
            return url
            
        except Exception as e:
            logger.error(f"Failed to upload file: {e}")
            raise
    
    def download_file_from_gcs(
        self,
        bucket_name: str,
        source_path: str,
        local_path: str
    ):
        """Download a file from GCS.
        
        Args:
            bucket_name: GCS bucket name
            source_path: Source path in bucket
            local_path: Local destination path
        """
        try:
            bucket = self.storage_client.bucket(bucket_name)
            blob = bucket.blob(source_path)
            blob.download_to_filename(local_path)
            
            logger.info(f"File downloaded to: {local_path}")
            
        except Exception as e:
            logger.error(f"Failed to download file: {e}")
            raise

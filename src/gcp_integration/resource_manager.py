"""GCP Resource Manager.

Handles provisioning and management of GCP compute resources for fine-tuning.
"""

import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from enum import Enum

from google.cloud import compute_v1
from google.oauth2.credentials import Credentials

logger = logging.getLogger(__name__)


class MachineType(Enum):
    """Supported GCP machine types for fine-tuning."""
    # Standard CPU machines
    N1_STANDARD_4 = "n1-standard-4"
    N1_STANDARD_8 = "n1-standard-8"
    N2_STANDARD_4 = "n2-standard-4"
    N2_STANDARD_8 = "n2-standard-8"
    
    # GPU machines
    N1_STANDARD_4_GPU = "n1-standard-4"  # With GPU attached
    N1_STANDARD_8_GPU = "n1-standard-8"  # With GPU attached
    
    # High-memory machines
    N1_HIGHMEM_8 = "n1-highmem-8"
    N2_HIGHMEM_8 = "n2-highmem-8"


class GPUType(Enum):
    """Supported GPU types."""
    NVIDIA_TESLA_T4 = "nvidia-tesla-t4"
    NVIDIA_TESLA_V100 = "nvidia-tesla-v100"
    NVIDIA_TESLA_P4 = "nvidia-tesla-p4"
    NVIDIA_TESLA_P100 = "nvidia-tesla-p100"
    NVIDIA_L4 = "nvidia-l4"
    NVIDIA_A100 = "nvidia-a100-80gb"


@dataclass
class VMConfig:
    """Configuration for a GCP VM instance."""
    name: str
    machine_type: str
    zone: str
    project_id: str
    disk_size_gb: int = 100
    gpu_type: Optional[str] = None
    gpu_count: int = 0
    preemptible: bool = False
    boot_disk_image: str = "projects/ml-images/global/images/family/pytorch-latest-gpu"
    metadata: Optional[Dict[str, str]] = None


class GCPResourceManager:
    """Manages GCP compute resources for fine-tuning."""
    
    def __init__(self, credentials: Credentials, project_id: str):
        """Initialize GCP Resource Manager.
        
        Args:
            credentials: GCP credentials
            project_id: GCP project ID
        """
        self.credentials = credentials
        self.project_id = project_id
        self.instance_client = compute_v1.InstancesClient(credentials=credentials)
        self.disks_client = compute_v1.DisksClient(credentials=credentials)
        
    def create_vm(self, config: VMConfig) -> Dict[str, Any]:
        """Create a VM instance for fine-tuning.
        
        Args:
            config: VM configuration
            
        Returns:
            Dictionary with VM details
            
        Raises:
            RuntimeError: If VM creation fails
        """
        logger.info(f"Creating VM instance: {config.name}")
        
        try:
            # Configure machine type
            machine_type = f"zones/{config.zone}/machineTypes/{config.machine_type}"
            
            # Configure boot disk
            disk = compute_v1.AttachedDisk()
            disk.boot = True
            disk.auto_delete = True
            disk.initialize_params = compute_v1.AttachedDiskInitializeParams()
            disk.initialize_params.source_image = config.boot_disk_image
            disk.initialize_params.disk_size_gb = config.disk_size_gb
            disk.initialize_params.disk_type = f"zones/{config.zone}/diskTypes/pd-standard"
            
            # Configure network
            network_interface = compute_v1.NetworkInterface()
            network_interface.network = "global/networks/default"
            access_config = compute_v1.AccessConfig()
            access_config.name = "External NAT"
            access_config.type_ = "ONE_TO_ONE_NAT"
            network_interface.access_configs = [access_config]
            
            # Create instance configuration
            instance = compute_v1.Instance()
            instance.name = config.name
            instance.machine_type = machine_type
            instance.disks = [disk]
            instance.network_interfaces = [network_interface]
            
            # Add GPU if specified
            if config.gpu_type and config.gpu_count > 0:
                accelerator = compute_v1.AcceleratorConfig()
                accelerator.accelerator_type = f"zones/{config.zone}/acceleratorTypes/{config.gpu_type}"
                accelerator.accelerator_count = config.gpu_count
                instance.guest_accelerators = [accelerator]
                
                # GPU instances require on-host maintenance
                instance.scheduling = compute_v1.Scheduling()
                instance.scheduling.on_host_maintenance = "TERMINATE"
            
            # Set preemptible if specified
            if config.preemptible:
                if not instance.scheduling:
                    instance.scheduling = compute_v1.Scheduling()
                instance.scheduling.preemptible = True
            
            # Add metadata
            if config.metadata:
                metadata = compute_v1.Metadata()
                metadata.items = [
                    {"key": k, "value": v}
                    for k, v in config.metadata.items()
                ]
                instance.metadata = metadata
            
            # Create the instance
            operation = self.instance_client.insert(
                project=config.project_id,
                zone=config.zone,
                instance_resource=instance
            )
            
            logger.info(f"VM creation initiated: {config.name}")
            
            return {
                "name": config.name,
                "zone": config.zone,
                "status": "PROVISIONING",
                "operation": operation.name
            }
            
        except Exception as e:
            logger.error(f"Failed to create VM: {e}")
            raise RuntimeError(f"VM creation failed: {e}")
    
    def get_vm_status(self, name: str, zone: str) -> Dict[str, Any]:
        """Get VM instance status.
        
        Args:
            name: VM instance name
            zone: GCP zone
            
        Returns:
            Dictionary with VM status information
        """
        try:
            instance = self.instance_client.get(
                project=self.project_id,
                zone=zone,
                instance=name
            )
            
            return {
                "name": instance.name,
                "status": instance.status,
                "machine_type": instance.machine_type.split('/')[-1],
                "internal_ip": instance.network_interfaces[0].network_ip if instance.network_interfaces else None,
                "external_ip": instance.network_interfaces[0].access_configs[0].nat_ip 
                    if instance.network_interfaces and instance.network_interfaces[0].access_configs else None,
            }
            
        except Exception as e:
            logger.error(f"Failed to get VM status: {e}")
            return {"name": name, "status": "ERROR", "error": str(e)}
    
    def start_vm(self, name: str, zone: str) -> Dict[str, Any]:
        """Start a stopped VM instance.
        
        Args:
            name: VM instance name
            zone: GCP zone
            
        Returns:
            Operation details
        """
        try:
            logger.info(f"Starting VM: {name}")
            operation = self.instance_client.start(
                project=self.project_id,
                zone=zone,
                instance=name
            )
            return {"status": "STARTING", "operation": operation.name}
        except Exception as e:
            logger.error(f"Failed to start VM: {e}")
            raise RuntimeError(f"Failed to start VM: {e}")
    
    def stop_vm(self, name: str, zone: str) -> Dict[str, Any]:
        """Stop a running VM instance.
        
        Args:
            name: VM instance name
            zone: GCP zone
            
        Returns:
            Operation details
        """
        try:
            logger.info(f"Stopping VM: {name}")
            operation = self.instance_client.stop(
                project=self.project_id,
                zone=zone,
                instance=name
            )
            return {"status": "STOPPING", "operation": operation.name}
        except Exception as e:
            logger.error(f"Failed to stop VM: {e}")
            raise RuntimeError(f"Failed to stop VM: {e}")
    
    def delete_vm(self, name: str, zone: str) -> Dict[str, Any]:
        """Delete a VM instance.
        
        Args:
            name: VM instance name
            zone: GCP zone
            
        Returns:
            Operation details
        """
        try:
            logger.info(f"Deleting VM: {name}")
            operation = self.instance_client.delete(
                project=self.project_id,
                zone=zone,
                instance=name
            )
            return {"status": "DELETING", "operation": operation.name}
        except Exception as e:
            logger.error(f"Failed to delete VM: {e}")
            raise RuntimeError(f"Failed to delete VM: {e}")
    
    def list_vms(self, zone: Optional[str] = None) -> List[Dict[str, Any]]:
        """List all VM instances.
        
        Args:
            zone: Optional zone filter
            
        Returns:
            List of VM instances
        """
        vms = []
        try:
            if zone:
                instances = self.instance_client.list(
                    project=self.project_id,
                    zone=zone
                )
                for instance in instances:
                    vms.append({
                        "name": instance.name,
                        "zone": zone,
                        "status": instance.status,
                        "machine_type": instance.machine_type.split('/')[-1],
                    })
            else:
                # List across all zones
                zones_client = compute_v1.ZonesClient(credentials=self.credentials)
                zones_list = zones_client.list(project=self.project_id)
                
                for z in zones_list:
                    try:
                        instances = self.instance_client.list(
                            project=self.project_id,
                            zone=z.name
                        )
                        for instance in instances:
                            vms.append({
                                "name": instance.name,
                                "zone": z.name,
                                "status": instance.status,
                                "machine_type": instance.machine_type.split('/')[-1],
                            })
                    except Exception as e:
                        logger.warning(f"Failed to list instances in zone {z.name}: {e}")
            
        except Exception as e:
            logger.error(f"Failed to list VMs: {e}")
        
        return vms
    
    def estimate_cost(self, config: VMConfig, hours: float = 1.0) -> Dict[str, Any]:
        """Estimate cost for running a VM.
        
        Args:
            config: VM configuration
            hours: Number of hours to estimate
            
        Returns:
            Cost estimation details
            
        Note:
            This provides rough estimates. Actual costs may vary.
            Pricing data should be updated regularly.
        """
        # Rough hourly pricing (as of 2024, subject to change)
        machine_pricing = {
            "n1-standard-4": 0.19,
            "n1-standard-8": 0.38,
            "n2-standard-4": 0.19,
            "n2-standard-8": 0.38,
            "n1-highmem-8": 0.47,
            "n2-highmem-8": 0.48,
        }
        
        gpu_pricing = {
            "nvidia-tesla-t4": 0.35,
            "nvidia-tesla-v100": 2.48,
            "nvidia-tesla-p4": 0.60,
            "nvidia-tesla-p100": 1.46,
            "nvidia-l4": 0.60,
            "nvidia-a100-80gb": 3.67,
        }
        
        # Calculate base machine cost
        base_cost = machine_pricing.get(config.machine_type, 0.20) * hours
        
        # Calculate GPU cost
        gpu_cost = 0.0
        if config.gpu_type and config.gpu_count > 0:
            gpu_cost = gpu_pricing.get(config.gpu_type, 0.50) * config.gpu_count * hours
        
        # Preemptible discount (approximately 60-80% cheaper)
        if config.preemptible:
            base_cost *= 0.3
            gpu_cost *= 0.3
        
        # Storage cost (rough estimate: $0.040/GB/month)
        storage_cost = (config.disk_size_gb * 0.040 / 730) * hours
        
        total_cost = base_cost + gpu_cost + storage_cost
        
        return {
            "hours": hours,
            "base_cost": round(base_cost, 2),
            "gpu_cost": round(gpu_cost, 2),
            "storage_cost": round(storage_cost, 2),
            "total_cost": round(total_cost, 2),
            "preemptible": config.preemptible,
            "note": "Estimates only. Actual costs may vary. Check GCP pricing for current rates."
        }

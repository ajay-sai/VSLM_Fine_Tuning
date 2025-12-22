"""Example: GCP Resource Management.

This script demonstrates how to use the GCP integration to manage resources.
"""

import logging
import sys
from pathlib import Path
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.gcp_integration.auth import GCPAuthenticator
from src.gcp_integration.resource_manager import (
    GCPResourceManager,
    VMConfig,
)
from src.gcp_integration.config import load_gcp_config
from src.utils.logging import setup_logging


def main():
    """Main function to demonstrate GCP resource management."""
    parser = argparse.ArgumentParser(
        description="GCP Resource Management Example"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gcp_config.yaml",
        help="Path to GCP configuration file"
    )
    parser.add_argument(
        "--service-account-key",
        type=str,
        required=True,
        help="Path to service account key JSON file"
    )
    parser.add_argument(
        "--action",
        type=str,
        choices=["create", "list", "status", "start", "stop", "delete", "estimate"],
        default="list",
        help="Action to perform"
    )
    parser.add_argument(
        "--vm-name",
        type=str,
        help="VM instance name (for create, status, start, stop, delete)"
    )
    parser.add_argument(
        "--zone",
        type=str,
        default="us-central1-a",
        help="GCP zone"
    )
    parser.add_argument(
        "--machine-type",
        type=str,
        default="n1-standard-4",
        help="Machine type for VM creation"
    )
    parser.add_argument(
        "--gpu-type",
        type=str,
        help="GPU type (e.g., nvidia-tesla-t4)"
    )
    parser.add_argument(
        "--gpu-count",
        type=int,
        default=0,
        help="Number of GPUs"
    )
    parser.add_argument(
        "--preemptible",
        action="store_true",
        help="Use preemptible instance"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(log_level="INFO")
    logger = logging.getLogger(__name__)
    
    # Load GCP config
    gcp_config = load_gcp_config(args.config)
    
    try:
        # Authenticate
        logger.info("Authenticating with GCP...")
        authenticator = GCPAuthenticator(
            service_account_file=args.service_account_key
        )
        credentials = authenticator.authenticate_with_service_account()
        project_id = authenticator.get_project_id()
        
        if not project_id:
            logger.error("Could not determine project ID from service account")
            sys.exit(1)
        
        logger.info(f"Authenticated with project: {project_id}")
        
        # Create resource manager
        resource_manager = GCPResourceManager(
            credentials=credentials,
            project_id=project_id
        )
        
        # Perform action
        if args.action == "list":
            logger.info("Listing VMs...")
            vms = resource_manager.list_vms(zone=args.zone)
            if vms:
                for vm in vms:
                    print(f"  - {vm['name']} ({vm['zone']}): {vm['status']}")
            else:
                print("  No VMs found")
        
        elif args.action == "create":
            if not args.vm_name:
                logger.error("--vm-name required for create action")
                sys.exit(1)
            
            logger.info(f"Creating VM: {args.vm_name}")
            vm_config = VMConfig(
                name=args.vm_name,
                machine_type=args.machine_type,
                zone=args.zone,
                project_id=project_id,
                gpu_type=args.gpu_type,
                gpu_count=args.gpu_count,
                preemptible=args.preemptible,
            )
            
            result = resource_manager.create_vm(vm_config)
            print(f"VM creation initiated: {result}")
            
            # Show cost estimate
            cost = resource_manager.estimate_cost(vm_config, hours=1.0)
            print(f"\nEstimated cost per hour: ${cost['total_cost']:.2f}")
            print(f"  Base: ${cost['base_cost']:.2f}")
            print(f"  GPU: ${cost['gpu_cost']:.2f}")
            print(f"  Storage: ${cost['storage_cost']:.2f}")
            print(f"Note: {cost['note']}")
        
        elif args.action == "status":
            if not args.vm_name:
                logger.error("--vm-name required for status action")
                sys.exit(1)
            
            logger.info(f"Getting status for VM: {args.vm_name}")
            status = resource_manager.get_vm_status(args.vm_name, args.zone)
            print(f"VM Status: {status}")
        
        elif args.action == "start":
            if not args.vm_name:
                logger.error("--vm-name required for start action")
                sys.exit(1)
            
            logger.info(f"Starting VM: {args.vm_name}")
            result = resource_manager.start_vm(args.vm_name, args.zone)
            print(f"VM start initiated: {result}")
        
        elif args.action == "stop":
            if not args.vm_name:
                logger.error("--vm-name required for stop action")
                sys.exit(1)
            
            logger.info(f"Stopping VM: {args.vm_name}")
            result = resource_manager.stop_vm(args.vm_name, args.zone)
            print(f"VM stop initiated: {result}")
        
        elif args.action == "delete":
            if not args.vm_name:
                logger.error("--vm-name required for delete action")
                sys.exit(1)
            
            logger.info(f"Deleting VM: {args.vm_name}")
            confirm = input(f"Are you sure you want to delete {args.vm_name}? (yes/no): ")
            if confirm.lower() == "yes":
                result = resource_manager.delete_vm(args.vm_name, args.zone)
                print(f"VM deletion initiated: {result}")
            else:
                print("Deletion cancelled")
        
        elif args.action == "estimate":
            logger.info("Estimating costs...")
            vm_config = VMConfig(
                name="estimate",
                machine_type=args.machine_type,
                zone=args.zone,
                project_id=project_id,
                gpu_type=args.gpu_type,
                gpu_count=args.gpu_count,
                preemptible=args.preemptible,
            )
            
            for hours in [1, 4, 8, 24]:
                cost = resource_manager.estimate_cost(vm_config, hours=hours)
                print(f"\n{hours} hour(s): ${cost['total_cost']:.2f}")
                print(f"  Base: ${cost['base_cost']:.2f}")
                print(f"  GPU: ${cost['gpu_cost']:.2f}")
                print(f"  Storage: ${cost['storage_cost']:.2f}")
        
        logger.info("Operation completed successfully")
        
    except Exception as e:
        logger.error(f"Operation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

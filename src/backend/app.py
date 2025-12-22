"""FastAPI backend application for GCP integration."""

import logging
import os
import uuid
from typing import Dict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    AuthRequest,
    AuthResponse,
    VMRequest,
    VMResponse,
    VMStatusResponse,
    TrainingRequest,
    TrainingResponse,
    JobStatusResponse,
    CostEstimateRequest,
    CostEstimateResponse,
)

# Import GCP integration modules
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from gcp_integration.auth import GCPAuthenticator
    from gcp_integration.resource_manager import GCPResourceManager, VMConfig
    from gcp_integration.training_orchestrator import (
        GCPTrainingOrchestrator,
        TrainingJobConfig,
    )
except ImportError as e:
    logging.warning(f"GCP integration modules not fully loaded: {e}")

logger = logging.getLogger(__name__)


# Session storage (in production, use Redis or similar)
sessions: Dict[str, Dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown events."""
    # Startup
    logger.info("Starting VSML Fine-Tuning API with GCP integration")
    yield
    # Shutdown
    logger.info("Shutting down VSML Fine-Tuning API")


# Create FastAPI app
app = FastAPI(
    title="VSML Fine-Tuning API",
    description="Backend API for GCP-integrated LLM fine-tuning",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS
cors_allowed_origins_env = os.getenv("CORS_ALLOWED_ORIGINS")
if cors_allowed_origins_env:
    allowed_origins = [origin.strip() for origin in cors_allowed_origins_env.split(",") if origin.strip()]
else:
    # Default to local development origins; override via CORS_ALLOWED_ORIGINS in production
    allowed_origins = [
        "http://localhost:8501",  # Streamlit default
        "http://localhost:8000",  # API server
        "http://127.0.0.1:8501",
        "http://127.0.0.1:8000",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependency: Get session
def get_session(session_id: str) -> Dict:
    """Get user session.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Session data
        
    Raises:
        HTTPException: If session not found
    """
    if session_id not in sessions:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session not found or expired"
        )
    return sessions[session_id]


# Dependency: Get authenticated session
def get_authenticated_session(session_id: str) -> Dict:
    """Get authenticated session.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Session data
        
    Raises:
        HTTPException: If not authenticated
    """
    session = get_session(session_id)
    if not session.get("authenticated"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated"
        )
    return session


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "VSML Fine-Tuning API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "auth": "/auth/login",
            "vms": "/gcp/vms",
            "training": "/gcp/training/submit",
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/auth/login", response_model=AuthResponse)
async def login(request: AuthRequest):
    """Authenticate user with GCP.
    
    Args:
        request: Authentication request
        
    Returns:
        Authentication response with session ID
    """
    try:
        session_id = str(uuid.uuid4())
        
        # Initialize authenticator
        if request.auth_type == "service_account":
            if not request.service_account_key:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Service account key required"
                )
            
            # Save service account key temporarily
            key_path = f".gcp_credentials/{session_id}_key.json"
            os.makedirs(".gcp_credentials", exist_ok=True)
            with open(key_path, 'w') as f:
                f.write(request.service_account_key)
            
            authenticator = GCPAuthenticator(service_account_file=key_path)
            credentials = authenticator.authenticate_with_service_account()
            project_id = authenticator.get_project_id()
            
            # Store session
            sessions[session_id] = {
                "session_id": session_id,
                "authenticated": True,
                "auth_type": "service_account",
                "project_id": project_id,
                "authenticator": authenticator,
                "credentials": credentials,
            }
            
            return AuthResponse(
                authenticated=True,
                session_id=session_id,
                project_id=project_id,
                message="Successfully authenticated with service account"
            )
            
        elif request.auth_type == "oauth":
            # OAuth flow requires user interaction
            # In a real implementation, this would redirect to OAuth consent
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="OAuth flow requires frontend implementation"
            )
        
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid auth_type. Use 'oauth' or 'service_account'"
            )
            
    except Exception as e:
        logger.error(f"Authentication failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Authentication failed: {str(e)}"
        )


@app.post("/auth/logout")
async def logout(session_id: str):
    """Logout and clear session.
    
    Args:
        session_id: Session identifier
    """
    if session_id in sessions:
        session = sessions[session_id]
        
        # Attempt to clean up in-memory credentials and client objects
        # This helps ensure sensitive data is cleared and resources are released.
        for key in ("credentials", "authenticator", "resource_manager", "training_orchestrator"):
            obj = session.pop(key, None)
            if obj is None:
                continue
            # Call a close method if the object exposes one (e.g., client sessions)
            close_method = getattr(obj, "close", None)
            if callable(close_method):
                try:
                    close_method()
                except Exception as e:
                    logger.warning(f"Failed to close {key} during logout for session {session_id}: {e}")
        
        # Clean up service account key if exists
        if session.get("auth_type") == "service_account":
            key_path = f".gcp_credentials/{session_id}_key.json"
            if os.path.exists(key_path):
                os.remove(key_path)
        
        # Finally, remove the session entry itself
        del sessions[session_id]
    
    return {"message": "Logged out successfully"}


@app.post("/gcp/vms", response_model=VMResponse)
async def create_vm(
    request: VMRequest,
    session_id: str
):
    """Create a GCP VM instance.
    
    Args:
        request: VM creation request
        session_id: User session ID
        
    Returns:
        VM creation response
    """
    session = get_authenticated_session(session_id)
    
    try:
        # Get resource manager
        resource_manager = GCPResourceManager(
            credentials=session["credentials"],
            project_id=session["project_id"]
        )
        
        # Create VM config
        vm_config = VMConfig(
            name=request.name,
            machine_type=request.machine_type,
            zone=request.zone,
            project_id=session["project_id"],
            disk_size_gb=request.disk_size_gb,
            gpu_type=request.gpu_type,
            gpu_count=request.gpu_count,
            preemptible=request.preemptible,
        )
        
        # Create VM
        result = resource_manager.create_vm(vm_config)
        
        return VMResponse(**result)
        
    except Exception as e:
        logger.error(f"Failed to create VM: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"VM creation failed: {str(e)}"
        )


@app.get("/gcp/vms/{name}", response_model=VMStatusResponse)
async def get_vm_status(
    name: str,
    zone: str,
    session_id: str
):
    """Get VM status.
    
    Args:
        name: VM instance name
        zone: GCP zone
        session_id: User session ID
        
    Returns:
        VM status
    """
    session = get_authenticated_session(session_id)
    
    try:
        resource_manager = GCPResourceManager(
            credentials=session["credentials"],
            project_id=session["project_id"]
        )
        
        result = resource_manager.get_vm_status(name, zone)
        return VMStatusResponse(**result)
        
    except Exception as e:
        logger.error(f"Failed to get VM status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get VM status: {str(e)}"
        )


@app.post("/gcp/vms/{name}/start", response_model=VMResponse)
async def start_vm(
    name: str,
    zone: str,
    session_id: str
):
    """Start a VM instance.
    
    Args:
        name: VM instance name
        zone: GCP zone
        session_id: User session ID
        
    Returns:
        Operation response
    """
    session = get_authenticated_session(session_id)
    
    try:
        resource_manager = GCPResourceManager(
            credentials=session["credentials"],
            project_id=session["project_id"]
        )
        
        result = resource_manager.start_vm(name, zone)
        return VMResponse(name=name, zone=zone, **result)
        
    except Exception as e:
        logger.error(f"Failed to start VM: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start VM: {str(e)}"
        )


@app.post("/gcp/vms/{name}/stop", response_model=VMResponse)
async def stop_vm(
    name: str,
    zone: str,
    session_id: str
):
    """Stop a VM instance.
    
    Args:
        name: VM instance name
        zone: GCP zone
        session_id: User session ID
        
    Returns:
        Operation response
    """
    session = get_authenticated_session(session_id)
    
    try:
        resource_manager = GCPResourceManager(
            credentials=session["credentials"],
            project_id=session["project_id"]
        )
        
        result = resource_manager.stop_vm(name, zone)
        return VMResponse(name=name, zone=zone, **result)
        
    except Exception as e:
        logger.error(f"Failed to stop VM: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to stop VM: {str(e)}"
        )


@app.delete("/gcp/vms/{name}", response_model=VMResponse)
async def delete_vm(
    name: str,
    zone: str,
    session_id: str
):
    """Delete a VM instance.
    
    Args:
        name: VM instance name
        zone: GCP zone
        session_id: User session ID
        
    Returns:
        Operation response
    """
    session = get_authenticated_session(session_id)
    
    try:
        resource_manager = GCPResourceManager(
            credentials=session["credentials"],
            project_id=session["project_id"]
        )
        
        result = resource_manager.delete_vm(name, zone)
        return VMResponse(name=name, zone=zone, **result)
        
    except Exception as e:
        logger.error(f"Failed to delete VM: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete VM: {str(e)}"
        )


@app.post("/gcp/training/submit", response_model=TrainingResponse)
async def submit_training_job(
    request: TrainingRequest,
    session_id: str
):
    """Submit a training job to GCP.
    
    Args:
        request: Training job request
        session_id: User session ID
        
    Returns:
        Training job response
    """
    session = get_authenticated_session(session_id)
    
    config_path = None
    try:
        # Initialize orchestrator
        orchestrator = GCPTrainingOrchestrator(
            credentials=session["credentials"],
            project_id=session["project_id"],
            default_bucket=request.storage_bucket
        )
        
        # Create training job config
        # Save config temporarily
        config_path = f"/tmp/training_config_{request.job_id}.yaml"
        import yaml
        with open(config_path, 'w') as f:
            yaml.dump(request.config, f)
        
        job_config = TrainingJobConfig(
            job_id=request.job_id,
            vm_name=request.vm_name,
            zone=request.zone,
            config_path=config_path,
            output_dir=f"/tmp/outputs/{request.job_id}",
            method=request.method,
            storage_bucket=request.storage_bucket,
        )
        
        # Submit job
        result = orchestrator.submit_training_job(job_config)
        
        return TrainingResponse(
            job_id=request.job_id,
            status=result["status"],
            message="Training job submitted successfully",
            command=result.get("command")
        )
        
    except Exception as e:
        logger.error(f"Failed to submit training job: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training job submission failed: {str(e)}"
        )
    finally:
        # Clean up temporary config file
        if config_path and os.path.exists(config_path):
            try:
                os.remove(config_path)
            except Exception as e:
                logger.warning(f"Failed to remove temporary config file {config_path}: {e}")


@app.get("/gcp/training/{job_id}", response_model=JobStatusResponse)
async def get_job_status(
    job_id: str,
    session_id: str
):
    """Get training job status.
    
    Args:
        job_id: Job identifier
        session_id: User session ID
        
    Returns:
        Job status
    """
    session = get_authenticated_session(session_id)
    
    try:
        orchestrator = GCPTrainingOrchestrator(
            credentials=session["credentials"],
            project_id=session["project_id"]
        )
        
        result = orchestrator.get_job_status(job_id)
        return JobStatusResponse(**result)
        
    except Exception as e:
        logger.error(f"Failed to get job status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get job status: {str(e)}"
        )


@app.post("/gcp/estimate-cost", response_model=CostEstimateResponse)
async def estimate_cost(request: CostEstimateRequest):
    """Estimate cost for VM configuration.
    
    This endpoint does NOT require authentication because it performs only
    local calculations using hardcoded pricing data. It does not access GCP
    APIs or resources. This is intentional to allow users to estimate costs
    before authenticating.
    
    Args:
        request: Cost estimation request
        
    Returns:
        Cost estimation based on static pricing data
        
    Note:
        Cost estimates use static pricing data (as of 2024) and may not
        reflect current GCP pricing. Actual costs may vary. This endpoint
        is exempt from authentication as it requires no GCP API access.
    """
    try:
        # Create temporary config for estimation
        vm_config = VMConfig(
            name="temp",
            machine_type=request.machine_type,
            zone="us-central1-a",
            project_id="temp",
            disk_size_gb=request.disk_size_gb,
            gpu_type=request.gpu_type,
            gpu_count=request.gpu_count,
            preemptible=request.preemptible,
        )
        
        # Use dummy credentials for estimation
        # Note: This is safe because estimate_cost() only performs local calculations
        # and never makes actual GCP API calls. Authentication is not required.
        from unittest.mock import MagicMock
        resource_manager = GCPResourceManager(
            credentials=MagicMock(),
            project_id="temp"
        )
        
        result = resource_manager.estimate_cost(vm_config, hours=request.hours)
        return CostEstimateResponse(**result)
        
    except Exception as e:
        logger.error(f"Cost estimation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Cost estimation failed: {str(e)}"
        )


def create_app() -> FastAPI:
    """Create and configure FastAPI app.
    
    Returns:
        Configured FastAPI application
    """
    return app


if __name__ == "__main__":
    import uvicorn
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )

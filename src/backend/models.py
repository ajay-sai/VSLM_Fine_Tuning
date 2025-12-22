"""Pydantic models for API requests and responses."""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from datetime import datetime


class UserSession(BaseModel):
    """User session model."""
    session_id: str
    user_email: Optional[str] = None
    project_id: Optional[str] = None
    authenticated: bool = False
    created_at: datetime = Field(default_factory=datetime.utcnow)


class AuthRequest(BaseModel):
    """Authentication request."""
    auth_type: str = Field(..., description="oauth or service_account")
    client_secrets: Optional[str] = None
    service_account_key: Optional[str] = None


class AuthResponse(BaseModel):
    """Authentication response."""
    authenticated: bool
    session_id: str
    project_id: Optional[str] = None
    message: str


class VMRequest(BaseModel):
    """VM creation request."""
    name: str = Field(..., description="VM instance name")
    machine_type: str = Field(default="n1-standard-4", description="Machine type")
    zone: str = Field(default="us-central1-a", description="GCP zone")
    disk_size_gb: int = Field(default=100, description="Boot disk size in GB")
    gpu_type: Optional[str] = Field(None, description="GPU type (optional)")
    gpu_count: int = Field(default=0, description="Number of GPUs")
    preemptible: bool = Field(default=False, description="Use preemptible instance")


class VMResponse(BaseModel):
    """VM operation response."""
    name: str
    zone: str
    status: str
    operation: Optional[str] = None
    error: Optional[str] = None


class VMStatusResponse(BaseModel):
    """VM status response."""
    name: str
    status: str
    machine_type: Optional[str] = None
    internal_ip: Optional[str] = None
    external_ip: Optional[str] = None
    error: Optional[str] = None


class TrainingRequest(BaseModel):
    """Training job submission request."""
    job_id: str
    vm_name: str
    zone: str
    method: str = Field(..., description="Training method: lora, qlora, unsloth, dpo")
    config: Dict[str, Any] = Field(..., description="Training configuration")
    storage_bucket: Optional[str] = None


class TrainingResponse(BaseModel):
    """Training job response."""
    job_id: str
    status: str
    message: str
    command: Optional[str] = None


class JobStatusResponse(BaseModel):
    """Job status response."""
    job_id: str
    status: str
    vm_name: Optional[str] = None
    method: Optional[str] = None
    submitted_at: Optional[float] = None
    config_url: Optional[str] = None


class CostEstimateRequest(BaseModel):
    """Cost estimation request."""
    machine_type: str
    gpu_type: Optional[str] = None
    gpu_count: int = 0
    disk_size_gb: int = 100
    preemptible: bool = False
    hours: float = 1.0


class CostEstimateResponse(BaseModel):
    """Cost estimation response."""
    hours: float
    base_cost: float
    gpu_cost: float
    storage_cost: float
    total_cost: float
    preemptible: bool
    note: str


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None

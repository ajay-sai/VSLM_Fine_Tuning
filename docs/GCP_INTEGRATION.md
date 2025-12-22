# GCP Integration Guide

## Overview

The VSML Fine-Tuning framework now includes comprehensive Google Cloud Platform (GCP) integration, enabling you to:

- **Authenticate** using Google accounts or service accounts
- **Provision** GCP compute resources (VMs with GPU/TPU support)
- **Train** models remotely on GCP infrastructure
- **Monitor** training jobs and retrieve results
- **Manage** costs with detailed estimates and preemptible instances

## Architecture

The GCP integration consists of three main components:

### 1. Authentication (`src/gcp_integration/auth.py`)
- OAuth2 flow for user authentication
- Service account authentication for automated workflows
- Credential management and token refresh

### 2. Resource Manager (`src/gcp_integration/resource_manager.py`)
- VM provisioning with GPU/TPU support
- Resource lifecycle management (start, stop, delete)
- Cost estimation and billing awareness

### 3. Training Orchestrator (`src/gcp_integration/training_orchestrator.py`)
- Remote training job submission
- Job monitoring and status tracking
- Result retrieval from GCS (Google Cloud Storage)

### 4. Backend API (`src/backend/app.py`)
- RESTful API built with FastAPI
- Session management
- Endpoints for all GCP operations

## Prerequisites

### 1. GCP Account and Project

1. Create a GCP account at https://cloud.google.com
2. Create a new project or use an existing one
3. Enable required APIs:
   - Compute Engine API
   - Cloud Storage API
   - IAM API

```bash
gcloud services enable compute.googleapis.com
gcloud services enable storage-api.googleapis.com
gcloud services enable iam.googleapis.com
```

### 2. Authentication Setup

#### Option A: Service Account (Recommended for automation)

1. Create a service account:
```bash
gcloud iam service-accounts create vsml-finetuning \
    --display-name="VSML Fine-Tuning Service Account"
```

2. Grant necessary permissions:
```bash
PROJECT_ID="your-project-id"
SERVICE_ACCOUNT="vsml-finetuning@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member="serviceAccount:${SERVICE_ACCOUNT}" \
    --role="roles/compute.admin"

gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member="serviceAccount:${SERVICE_ACCOUNT}" \
    --role="roles/storage.admin"
```

3. Download the service account key:
```bash
gcloud iam service-accounts keys create service_account_key.json \
    --iam-account=${SERVICE_ACCOUNT}
```

**⚠️ SECURITY WARNING:** Never commit service account keys to version control!

#### Option B: OAuth (For interactive use)

1. Go to GCP Console → APIs & Services → Credentials
2. Create OAuth 2.0 Client ID (Application type: Desktop app)
3. Download the client secrets JSON file

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The GCP-specific dependencies include:
- `fastapi` - Backend API framework
- `uvicorn` - ASGI server
- `google-cloud-compute` - Compute Engine client
- `google-cloud-storage` - Cloud Storage client
- `google-auth` - Authentication libraries

## Configuration

### 1. Create GCP Configuration

Edit `configs/gcp_config.yaml`:

```yaml
gcp:
  auth_type: "service_account"
  service_account_file: "path/to/service_account_key.json"
  project_id: "your-project-id"
  default_zone: "us-central1-a"
  storage_bucket: "your-bucket-name"  # Optional

vm_defaults:
  gpu_t4:
    machine_type: "n1-standard-4"
    disk_size_gb: 100
    gpu_type: "nvidia-tesla-t4"
    gpu_count: 1
    preemptible: false

training:
  default_timeout_hours: 24
  max_retries: 3
```

### 2. Set Environment Variables

```bash
export GCP_PROJECT_ID="your-project-id"
export GCP_SERVICE_ACCOUNT_KEY="path/to/service_account_key.json"
```

## Usage

### Method 1: Using the Backend API

#### Start the API Server

```bash
python examples/launch_gcp_backend.py --config configs/gcp_config.yaml
```

The API will be available at `http://localhost:8000`

#### API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

#### Example API Workflow

**1. Authenticate:**
```bash
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{
    "auth_type": "service_account",
    "service_account_key": "'"$(cat service_account_key.json)"'"
  }'
```

Response:
```json
{
  "authenticated": true,
  "session_id": "abc123...",
  "project_id": "your-project-id",
  "message": "Successfully authenticated"
}
```

**2. Create a VM:**
```bash
SESSION_ID="abc123..."

curl -X POST "http://localhost:8000/gcp/vms?session_id=$SESSION_ID" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "vsml-training-vm",
    "machine_type": "n1-standard-4",
    "zone": "us-central1-a",
    "gpu_type": "nvidia-tesla-t4",
    "gpu_count": 1,
    "disk_size_gb": 100
  }'
```

**3. Check VM Status:**
```bash
curl "http://localhost:8000/gcp/vms/vsml-training-vm?zone=us-central1-a&session_id=$SESSION_ID"
```

**4. Estimate Costs:**
```bash
curl -X POST http://localhost:8000/gcp/estimate-cost \
  -H "Content-Type: application/json" \
  -d '{
    "machine_type": "n1-standard-4",
    "gpu_type": "nvidia-tesla-t4",
    "gpu_count": 1,
    "hours": 8.0
  }'
```

**5. Submit Training Job:**
```bash
curl -X POST "http://localhost:8000/gcp/training/submit?session_id=$SESSION_ID" \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "training-job-001",
    "vm_name": "vsml-training-vm",
    "zone": "us-central1-a",
    "method": "unsloth",
    "config": {
      "model": {"name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"},
      "lora": {"r": 16, "lora_alpha": 32},
      "dataset": {"name": "alpaca", "max_samples": 1000},
      "training": {"num_train_epochs": 3}
    }
  }'
```

### Method 2: Using Python SDK

```python
from src.gcp_integration.auth import GCPAuthenticator
from src.gcp_integration.resource_manager import GCPResourceManager, VMConfig
from src.gcp_integration.training_orchestrator import GCPTrainingOrchestrator

# Authenticate
auth = GCPAuthenticator(service_account_file="service_account_key.json")
credentials = auth.authenticate_with_service_account()
project_id = auth.get_project_id()

# Create resource manager
resource_mgr = GCPResourceManager(credentials, project_id)

# Create a VM
vm_config = VMConfig(
    name="my-training-vm",
    machine_type="n1-standard-4",
    zone="us-central1-a",
    project_id=project_id,
    gpu_type="nvidia-tesla-t4",
    gpu_count=1,
)

result = resource_mgr.create_vm(vm_config)
print(f"VM created: {result}")

# Estimate costs
cost = resource_mgr.estimate_cost(vm_config, hours=8)
print(f"Estimated cost for 8 hours: ${cost['total_cost']:.2f}")
```

### Method 3: Using Command-Line Tools

```bash
# List all VMs
python examples/gcp_resource_example.py \
  --service-account-key service_account_key.json \
  --action list

# Create a VM with GPU
python examples/gcp_resource_example.py \
  --service-account-key service_account_key.json \
  --action create \
  --vm-name my-training-vm \
  --machine-type n1-standard-4 \
  --gpu-type nvidia-tesla-t4 \
  --gpu-count 1

# Get VM status
python examples/gcp_resource_example.py \
  --service-account-key service_account_key.json \
  --action status \
  --vm-name my-training-vm

# Estimate costs
python examples/gcp_resource_example.py \
  --service-account-key service_account_key.json \
  --action estimate \
  --machine-type n1-standard-4 \
  --gpu-type nvidia-tesla-t4 \
  --gpu-count 1
```

## Cost Management

### Understanding GCP Pricing

The resource manager includes a cost estimation feature. Prices are approximate and based on us-central1 region:

**Machine Types (per hour):**
- n1-standard-4 (4 vCPU, 15 GB): ~$0.19
- n1-standard-8 (8 vCPU, 30 GB): ~$0.38
- n2-highmem-8 (8 vCPU, 64 GB): ~$0.48

**GPUs (per hour per GPU):**
- NVIDIA Tesla T4: ~$0.35
- NVIDIA Tesla P4: ~$0.60
- NVIDIA Tesla V100: ~$2.48
- NVIDIA A100 (80GB): ~$3.67

**Preemptible Instances:**
- 60-80% cheaper than regular instances
- Can be terminated at any time
- Great for fault-tolerant workloads

### Cost Optimization Tips

1. **Use Preemptible Instances:** Set `preemptible: true` for ~70% savings
2. **Stop VMs When Not Training:** VMs stopped still incur storage costs but save compute
3. **Use Appropriate Machine Types:** Don't over-provision resources
4. **Set Up Billing Alerts:** Configure budget alerts in GCP Console
5. **Clean Up Resources:** Delete VMs and storage buckets when done

### Example: Cost-Optimized Training

```python
# Use preemptible T4 instance for cost savings
vm_config = VMConfig(
    name="budget-training-vm",
    machine_type="n1-standard-4",
    zone="us-central1-a",
    project_id=project_id,
    gpu_type="nvidia-tesla-t4",
    gpu_count=1,
    preemptible=True,  # 70% cheaper!
    disk_size_gb=100,
)

# Estimated cost: ~$0.16/hour vs ~$0.54/hour for non-preemptible
```

## Integration with Streamlit UI

The GCP integration can be accessed through the Streamlit UI:

1. Start the backend API:
```bash
python examples/launch_gcp_backend.py
```

2. Start Streamlit (in another terminal):
```bash
streamlit run streamlit_app.py
```

3. Navigate to the GCP section in the UI to:
   - Authenticate with your GCP account
   - Browse and manage VMs
   - Submit training jobs
   - Monitor costs

## Security Best Practices

1. **Never commit credentials to version control**
   - Service account keys are in `.gitignore`
   - Use environment variables or secure vaults

2. **Use least-privilege IAM roles**
   - Only grant necessary permissions
   - Create separate service accounts for different purposes

3. **Rotate credentials regularly**
   - Set up automatic key rotation
   - Monitor unusual access patterns

4. **Enable audit logging**
   - Track all API calls and resource changes
   - Set up alerts for suspicious activity

5. **Use VPC and firewall rules**
   - Restrict network access to VMs
   - Use Identity-Aware Proxy (IAP) for SSH access

## Troubleshooting

### Authentication Issues

**Problem:** "Could not authenticate with service account"
- **Solution:** Verify the service account key JSON is valid and not expired
- Check that the service account has necessary IAM roles

### VM Creation Failures

**Problem:** "Quota exceeded" error
- **Solution:** Check your GCP quotas in Console → IAM → Quotas
- Request quota increases if needed

**Problem:** "GPU type not available in zone"
- **Solution:** Try a different zone or GPU type
- Check GPU availability: https://cloud.google.com/compute/docs/gpus/gpu-regions-zones

### Connection Issues

**Problem:** Cannot connect to API server
- **Solution:** Check firewall rules and server logs
- Verify the port is not already in use

## Advanced Topics

### Custom VM Images

Create custom VM images with pre-installed dependencies:

```bash
# Start with a base GPU image
gcloud compute images create vsml-base-image \
  --source-disk vsml-setup-vm \
  --source-disk-zone us-central1-a
```

### TPU Support

TPU support can be added by:
1. Using TPU-compatible machine types
2. Installing TPU-specific dependencies
3. Modifying training scripts for TPU execution

### Multi-Region Deployment

For high availability:
- Deploy VMs across multiple regions
- Use Cloud Load Balancing
- Replicate storage buckets

## Resources

- [GCP Compute Engine Documentation](https://cloud.google.com/compute/docs)
- [GCP Pricing Calculator](https://cloud.google.com/products/calculator)
- [GCP Free Tier](https://cloud.google.com/free)
- [GCP Best Practices](https://cloud.google.com/docs/enterprise/best-practices-for-enterprise-organizations)

## Support

For issues or questions:
- Open an issue on GitHub
- Check the [troubleshooting guide](../docs/TROUBLESHOOTING.md)
- Review [example scripts](../examples/)

## What's Next?

- [ ] OAuth2 web flow implementation
- [ ] TPU support
- [ ] Kubernetes integration
- [ ] Multi-cloud support (AWS, Azure)
- [ ] Enhanced monitoring and logging
- [ ] Automated cost optimization

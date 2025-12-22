# GCP Integration Quick Start

This guide will get you up and running with GCP integration in under 10 minutes.

## Prerequisites

- GCP account with billing enabled
- Python 3.8+
- Git

## Step 1: Set Up GCP Project (5 minutes)

### Create Project and Enable APIs

```bash
# Set your project ID
export PROJECT_ID="vsml-finetuning-$(date +%s)"

# Create project
gcloud projects create $PROJECT_ID
gcloud config set project $PROJECT_ID

# Enable billing (replace BILLING_ACCOUNT_ID with your billing account)
# Find your billing account: gcloud billing accounts list
gcloud billing projects link $PROJECT_ID --billing-account=BILLING_ACCOUNT_ID

# Enable required APIs
gcloud services enable compute.googleapis.com
gcloud services enable storage-api.googleapis.com
```

### Create Service Account

```bash
# Create service account
gcloud iam service-accounts create vsml-finetuning \
    --display-name="VSML Fine-Tuning"

# Get service account email
SERVICE_ACCOUNT="vsml-finetuning@${PROJECT_ID}.iam.gserviceaccount.com"

# Grant permissions
gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member="serviceAccount:${SERVICE_ACCOUNT}" \
    --role="roles/compute.admin"

gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member="serviceAccount:${SERVICE_ACCOUNT}" \
    --role="roles/storage.admin"

# Create and download key
gcloud iam service-accounts keys create ~/gcp-key.json \
    --iam-account=${SERVICE_ACCOUNT}

echo "✅ Service account key saved to ~/gcp-key.json"
```

## Step 2: Install Dependencies (2 minutes)

```bash
# Clone repository (if not already done)
git clone https://github.com/ajay-sai/VSML_Fine_Tuning.git
cd VSML_Fine_Tuning

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

echo "✅ Dependencies installed"
```

## Step 3: Configure (1 minute)

Edit `configs/gcp_config.yaml`:

```yaml
gcp:
  auth_type: "service_account"
  service_account_file: "~/gcp-key.json"  # Path to your key
  project_id: "your-project-id"           # Your project ID
  default_zone: "us-central1-a"
```

Or use environment variables:

```bash
export GCP_SERVICE_ACCOUNT_KEY=~/gcp-key.json
export GCP_PROJECT_ID=$PROJECT_ID
```

## Step 4: Test Connection (1 minute)

### Test Authentication and List Resources

```bash
python examples/gcp_resource_example.py \
  --service-account-key ~/gcp-key.json \
  --action list

# Should output: "No VMs found" (if no VMs exist yet)
echo "✅ Connection successful!"
```

### Estimate Costs

```bash
python examples/gcp_resource_example.py \
  --service-account-key ~/gcp-key.json \
  --action estimate \
  --machine-type n1-standard-4 \
  --gpu-type nvidia-tesla-t4 \
  --gpu-count 1
```

## Step 5: Create Your First VM (1 minute)

### Create a GPU-enabled VM

```bash
python examples/gcp_resource_example.py \
  --service-account-key ~/gcp-key.json \
  --action create \
  --vm-name my-first-training-vm \
  --machine-type n1-standard-4 \
  --gpu-type nvidia-tesla-t4 \
  --gpu-count 1 \
  --zone us-central1-a

echo "✅ VM created! (takes ~2-3 minutes to provision)"
```

### Check VM Status

```bash
# Wait a minute, then check status
sleep 60
python examples/gcp_resource_example.py \
  --service-account-key ~/gcp-key.json \
  --action status \
  --vm-name my-first-training-vm \
  --zone us-central1-a
```

## Step 6: Use the API (Optional)

### Start API Server

```bash
# In one terminal
python examples/launch_gcp_backend.py --config configs/gcp_config.yaml

# API will be available at http://localhost:8000
# Visit http://localhost:8000/docs for interactive API documentation
```

### Test API

```bash
# In another terminal
# 1. Authenticate
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d "{
    \"auth_type\": \"service_account\",
    \"service_account_key\": \"$(cat ~/gcp-key.json)\"
  }"

# Save the session_id from the response
export SESSION_ID="<session-id-from-response>"

# 2. List VMs
curl "http://localhost:8000/gcp/vms?session_id=$SESSION_ID"

# 3. Get cost estimate
curl -X POST http://localhost:8000/gcp/estimate-cost \
  -H "Content-Type: application/json" \
  -d '{
    "machine_type": "n1-standard-4",
    "gpu_type": "nvidia-tesla-t4",
    "gpu_count": 1,
    "hours": 8.0
  }'
```

## Clean Up

When you're done testing:

```bash
# Delete the VM
python examples/gcp_resource_example.py \
  --service-account-key ~/gcp-key.json \
  --action delete \
  --vm-name my-first-training-vm \
  --zone us-central1-a

# Remove service account key
rm ~/gcp-key.json

echo "✅ Clean up complete"
```

## Cost Management Tips

### Using Preemptible Instances (70% Savings!)

```bash
# Add --preemptible flag to create command
python examples/gcp_resource_example.py \
  --service-account-key ~/gcp-key.json \
  --action create \
  --vm-name preemptible-vm \
  --machine-type n1-standard-4 \
  --gpu-type nvidia-tesla-t4 \
  --gpu-count 1 \
  --preemptible  # <-- This saves ~70% on costs!
```

**Preemptible instance costs:**
- n1-standard-4 + T4 GPU: ~$0.16/hour (vs ~$0.54 regular)
- Perfect for training jobs that can handle interruptions

### Stop VMs When Not Training

```bash
# Stop (not delete) to save compute costs but keep disk
python examples/gcp_resource_example.py \
  --service-account-key ~/gcp-key.json \
  --action stop \
  --vm-name my-training-vm

# Start again when ready
python examples/gcp_resource_example.py \
  --service-account-key ~/gcp-key.json \
  --action start \
  --vm-name my-training-vm
```

### Set Up Billing Alerts

1. Go to GCP Console → Billing → Budgets & alerts
2. Create a budget (e.g., $50/month)
3. Set alerts at 50%, 90%, 100%

## Next Steps

- 📖 Read the [full GCP Integration Guide](GCP_INTEGRATION.md)
- 🚀 Try [running a training job on GCP](GCP_INTEGRATION.md#usage)
- 💰 Learn more about [cost optimization](GCP_INTEGRATION.md#cost-management)
- 🔒 Review [security best practices](GCP_INTEGRATION.md#security-best-practices)

## Troubleshooting

### "Quota exceeded" error
- Check quotas: GCP Console → IAM → Quotas
- Request increases for GPUs, CPUs, or storage

### "Permission denied" error
- Verify service account has correct IAM roles
- Check that APIs are enabled in your project

### "GPU not available in zone" error
- Try a different zone: `us-central1-b`, `us-west1-b`, etc.
- Check GPU availability: https://cloud.google.com/compute/docs/gpus/gpu-regions-zones

## Support

- 📚 [Full Documentation](GCP_INTEGRATION.md)
- 🐛 [Report Issues](https://github.com/ajay-sai/VSML_Fine_Tuning/issues)
- 💬 [Discussions](https://github.com/ajay-sai/VSML_Fine_Tuning/discussions)

---

**Security Note:** Never commit your service account key (`gcp-key.json`) to version control!

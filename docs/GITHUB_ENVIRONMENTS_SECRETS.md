# GitHub Environments and Secrets Configuration

This document outlines the recommended GitHub environments and secrets for the VSML Fine-Tuning project.

## Overview

This project primarily runs locally or in development environments. However, if you plan to use GitHub Actions for CI/CD, automated testing, or deployment, you'll need to configure appropriate environments and secrets.

## Recommended Environments

### 1. Development Environment
**Purpose**: For testing Copilot agent changes and development workflows

**Configuration**:
- No deployment protection rules needed
- Used for: Pull request validation, Copilot agent testing

### 2. Production Environment (Optional)
**Purpose**: If deploying the Streamlit app to a hosted service

**Configuration**:
- Enable deployment protection rules
- Require reviewers before deployment
- Used for: Production deployments

## Required Secrets

Based on the project dependencies and functionality, here are the recommended secrets:

### Core Secrets

#### `HF_TOKEN` (Hugging Face Token)
- **Required**: Conditional — only for gated/private models or datasets, or when authentication is needed in CI
- **Type**: Repository or Environment Secret
- **Description**: Hugging Face API token for accessing gated/private models and datasets, or for authenticated access in automated workflows. Public models and datasets can be used without a token.
- **How to get**: 
  1. Go to https://huggingface.co/settings/tokens
  2. Create a new token with "Read" access
  3. Copy the token value
- **Scope**: Repository-wide or Environment-specific (recommended for workflows that rely on gated/private resources; optional if using only public assets)

#### `WANDB_API_KEY` (Weights & Biases)
- **Required**: Optional (only if using W&B for experiment tracking)
- **Type**: Repository or Environment Secret
- **Description**: W&B API key for logging training metrics
- **How to get**:
  1. Go to https://wandb.ai/settings
  2. Copy your API key
- **Scope**: Repository-wide or Environment-specific
- **Note**: Can be disabled by setting `wandb.init(mode="disabled")`

### Optional Secrets

#### `STREAMLIT_SHARING_EMAIL` (Streamlit Cloud)
- **Required**: Only if deploying to Streamlit Cloud
- **Type**: Environment Secret (Production)
- **Description**: Email for Streamlit Cloud deployment
- **Scope**: Production environment only

#### `OLLAMA_API_KEY` (Ollama)
- **Required**: Only if using Ollama for model serving
- **Type**: Environment Secret
- **Description**: API key for Ollama service (if self-hosted)
- **Scope**: Environment-specific

## Environment Variables

These are non-sensitive configuration values that can be set as Environment Variables (not secrets):

### Repository-Level Variables

1. **`PYTHON_VERSION`**
   - Value: `"3.10"`
   - Description: Python version for CI/CD

2. **`STREAMLIT_SERVER_PORT`**
   - Value: `"8501"`
   - Description: Default Streamlit server port

3. **`STREAMLIT_BROWSER_GATHER_USAGE_STATS`**
   - Value: `"false"`
   - Description: Disable Streamlit telemetry

4. **`HF_HUB_DISABLE_TELEMETRY`**
   - Value: `"1"`
   - Description: Disable Hugging Face telemetry

5. **`DEFAULT_MODEL`**
   - Value: `"HuggingFaceTB/SmolLM2-135M"`
   - Description: Default model for CPU testing

6. **`DEFAULT_DATASET`**
   - Value: `"alpaca"`
   - Description: Default dataset for testing

## Setup Instructions

### For Repository Owners

1. **Navigate to Repository Settings**
   ```
   https://github.com/ajay-sai/VSML_Fine_Tuning/settings
   ```

2. **Add Repository Secrets**
   - Go to `Settings > Secrets and variables > Actions`
   - Click "New repository secret"
   - Add `HF_TOKEN` with your Hugging Face token
   - (Optional) Add `WANDB_API_KEY` if using W&B

3. **Create Environments** (if needed for deployments)
   - Go to `Settings > Environments`
   - Click "New environment"
   - Name it "production" or "development"
   - Configure protection rules as needed
   - Add environment-specific secrets

4. **Add Environment Variables**
   - Go to `Settings > Secrets and variables > Actions > Variables`
   - Click "New repository variable"
   - Add the variables listed above

### For Contributors

Contributors don't need access to secrets. However, they should:

1. **Set up local environment variables**:
   ```bash
   # Create .env file (not committed to git)
   cat > .env << 'EOF'
   HF_TOKEN=your_token_here
   WANDB_API_KEY=your_key_here  # Optional
   STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
   HF_HUB_DISABLE_TELEMETRY=1
   EOF
   ```

2. **Or export them directly**:
   ```bash
   export HF_TOKEN="your_token_here"
   export WANDB_API_KEY="your_key_here"  # Optional
   ```

## Security Best Practices

1. **Never commit secrets to the repository**
   - The `.env` file is in `.gitignore`
   - Never hardcode tokens in code

2. **Use least privilege principle**
   - HF_TOKEN: Use "Read" access only (not "Write")
   - Create separate tokens for different environments

3. **Rotate secrets regularly**
   - Change tokens every 6 months or when compromised
   - Update in GitHub Secrets immediately

4. **Use environment-specific secrets**
   - Development environment: Use test/dummy data when possible
   - Production environment: Use production tokens with strict access

5. **Monitor secret usage**
   - Check GitHub Actions logs for unauthorized access
   - Review audit logs regularly

## Secrets Not Required

The following are **NOT** required for this project:

- ❌ AWS credentials (not using AWS services)
- ❌ Azure credentials (not using Azure)
- ❌ Docker Hub credentials (not building/pushing containers in CI)
- ❌ Database credentials (no database used)
- ❌ SSH keys (not deploying via SSH)
- ❌ Slack/Discord webhooks (no notifications configured)

## Current Configuration Status

Based on the current implementation:

✅ **Minimal Configuration Needed**
- The project is designed to run locally
- Streamlit config disables external connections
- GitHub Actions setup steps handle dependency installation
- No deployment pipeline configured

❓ **Optional Enhancements**
- Add `HF_TOKEN` if you need access to gated models (e.g., Llama-2)
- Add `WANDB_API_KEY` if you want to track experiments
- Set up environments if you plan to deploy the Streamlit app

## Example GitHub Actions Workflow (Optional)

If you want to add CI/CD, here's a minimal workflow:

```yaml
# .github/workflows/test.yml
name: Test
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.10'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Run tests
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
          STREAMLIT_BROWSER_GATHER_USAGE_STATS: false
        run: |
          pytest tests/
```

## Questions?

If you have questions about secrets configuration:
1. Check the [GitHub Docs](https://docs.github.com/en/actions/security-guides/encrypted-secrets)
2. Review the [Hugging Face Token Docs](https://huggingface.co/docs/hub/security-tokens)
3. See [Streamlit Deployment Docs](https://docs.streamlit.io/streamlit-community-cloud/get-started/deploy-an-app)

## Summary

**Minimum Required Setup:**
- ✅ No secrets needed for basic local usage
- ✅ `HF_TOKEN` only if using gated models or private datasets
- ✅ GitHub Actions setup steps handle dependencies

**Optional Setup:**
- 🔄 `WANDB_API_KEY` for experiment tracking
- 🔄 Environment configuration for deployments
- 🔄 CI/CD workflows with GitHub Actions

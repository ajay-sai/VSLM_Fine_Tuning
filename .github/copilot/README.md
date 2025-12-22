# GitHub Copilot Actions Setup Steps

This directory contains configuration for GitHub Copilot's coding agent environment setup.

## Purpose

The `setup-steps.yml` file configures the environment before the firewall is enabled, allowing the Streamlit app to run properly without being blocked by firewall rules.

## What It Does

1. **Installs Dependencies**: Installs required Python packages (streamlit, pandas, pyyaml, datasets, huggingface-hub)

2. **Configures Streamlit**: Creates a `~/.streamlit/config.toml` file that disables external connections:
   - Disables usage statistics (prevents connection to checkip.amazonaws.com)
   - Enables headless mode
   - Disables CORS and XSRF protection

3. **Sets Environment Variables**:
   - `STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`: Disables Streamlit metrics
   - `HF_HUB_DISABLE_TELEMETRY=1`: Disables Hugging Face telemetry
   - `HF_HUB_OFFLINE=0`: Allows Hugging Face downloads during setup

4. **Pre-caches Dataset**: Creates a mock dataset cache to minimize runtime downloads

## Firewall Issues Resolved

This setup addresses the following blocked connections:
- ✅ `checkip.amazonaws.com` - Used by Streamlit for external IP detection (disabled)
- ✅ `huggingface.co` - Used for dataset loading (dependencies installed during setup)

## How It Works

According to [GitHub's documentation](https://docs.github.com/en/copilot/how-tos/use-copilot-agents/coding-agent/customize-the-agent-environment), these setup steps run **before** the firewall is enabled, allowing necessary downloads and configuration.

## Local Testing

To test the Streamlit app locally with similar settings:

```bash
# Copy the config (already in repo)
cp .streamlit/config.toml ~/.streamlit/config.toml

# Set environment variables
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export HF_HUB_DISABLE_TELEMETRY=1

# Launch the app
streamlit run streamlit_app.py
```

## References

- [Customize the agent environment](https://docs.github.com/en/copilot/how-tos/use-copilot-agents/coding-agent/customize-the-agent-environment)
- [Streamlit Configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)
- [Hugging Face Hub Environment Variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)
- [GitHub Environments and Secrets Setup](../../docs/GITHUB_ENVIRONMENTS_SECRETS.md) - Detailed guide for configuring secrets

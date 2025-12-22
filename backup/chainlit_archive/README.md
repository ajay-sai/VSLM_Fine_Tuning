# Chainlit UI Archive

This directory contains the legacy Chainlit-based UI implementation that was replaced by Streamlit.

## Contents

- **chainlit_app_archived.py** - Original Chainlit application (archived)
- **chainlit_app_backup.py** - Backup version of Chainlit application
- **chainlit.md** - Chainlit welcome screen markdown
- **.chainlit/** - Chainlit configuration directory
- **docs/** - Chainlit-specific documentation
  - `CHAINLIT_UI.md` - Chainlit UI documentation
  - `CHAINLIT_QUICKSTART.md` - Quick start guide for Chainlit
  - `CHAINLIT_FEATURE_SUMMARY.md` - Feature summary for Chainlit UI
- **examples/** - Chainlit example files
  - `demo_chainlit_ui.py` - Demo script for Chainlit UI
- **tests/** - Chainlit test files
  - `test_chainlit_ui.py` - Tests for Chainlit UI

## Migration

The project has migrated from Chainlit to Streamlit for the interactive UI. The Streamlit implementation provides:

- Multi-page workflow interface
- Visual configuration with sliders and dropdowns
- Real-time dataset preview
- Live training progress monitoring
- Model download and export options
- Mobile GGUF export for Unsloth models

## Current UI

The current UI is implemented in:
- **streamlit_app.py** (root directory)
- Launch scripts: `launch_ui.sh` (Linux/Mac) and `launch_ui.bat` (Windows)
- Documentation: `docs/STREAMLIT_UI.md` and `docs/STREAMLIT_QUICKSTART.md`

## Archived Date

December 2025

## Notes

These files are kept for reference purposes. They are not actively maintained and may not work with current dependencies.

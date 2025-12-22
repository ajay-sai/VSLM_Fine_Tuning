#!/usr/bin/env bash
# Launch the VSML Fine-Tuning Streamlit UI
#
# Usage:
#   ./launch_ui.sh [--port PORT]
#
# Options:
#   --port PORT    Run on specified port (default: 8501)

set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
# NOTE: This port must match the port in .streamlit/config.toml for consistency
PORT=8501

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --port)
            PORT="$2"
            shift 2
            ;;
        --help)
            echo "Launch VSML Fine-Tuning Streamlit UI"
            echo ""
            echo "Usage: ./launch_ui.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --port PORT    Run on specified port (default: 8501)"
            echo "  --help         Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

echo -e "${BLUE}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║     VSML Fine-Tuning - Interactive Streamlit UI             ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""

# Check if streamlit is installed
if ! python -c "import streamlit" 2>/dev/null; then
    echo -e "${YELLOW}⚠️  Streamlit not found. Installing dependencies...${NC}"
    pip install -r requirements.txt
    echo -e "${GREEN}✅ Dependencies installed${NC}"
    echo ""
else
    # Check streamlit version
    STREAMLIT_VERSION=$(python -c "import streamlit; print(streamlit.__version__)" 2>/dev/null || echo "0.0.0")
    echo -e "${GREEN}✅ Streamlit ${STREAMLIT_VERSION} detected${NC}"
    echo ""
fi

# Check if streamlit_app.py exists
if [ ! -f "streamlit_app.py" ]; then
    echo -e "${YELLOW}⚠️  Error: streamlit_app.py not found${NC}"
    echo "Make sure you're running this script from the repository root"
    exit 1
fi

echo -e "${GREEN}🚀 Starting Streamlit UI...${NC}"
echo ""
echo -e "${BLUE}📝 Features:${NC}"
echo "  • Multi-page workflow interface"
echo "  • Visual configuration with sliders and dropdowns"
echo "  • Real-time dataset preview"
echo "  • Live training progress monitoring"
echo "  • Model download and export options"
echo "  • Mobile GGUF export for Unsloth models"
echo ""
echo -e "${BLUE}📚 Documentation:${NC}"
echo "  • Quick Start: docs/STREAMLIT_QUICKSTART.md"
echo "  • Full Guide:  docs/STREAMLIT_UI.md"
echo ""
echo -e "${BLUE}🌐 Opening browser at http://localhost:${PORT}${NC}"
echo ""
echo -e "${YELLOW}Press Ctrl+C to stop the server${NC}"
echo ""

# Launch Streamlit
streamlit run streamlit_app.py --server.port "$PORT" --server.headless true

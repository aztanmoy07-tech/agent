# Local Coding Agent

A terminal-based AI coding assistant that runs locally on an NVIDIA GPU (via Ollama or any OpenAI-compatible runtime) or via the Anthropic Messages API.

## Features
- **Workspace-confined tools:** `list_dir`, `read_file` (with optional `start_line`/`end_line`), `search_files`, `write_file`, `edit_file`, and `run_command` (with confirmation prompt and timeout).
- **Secret protection:** Blocks `.env`, keys, certificates, and credential files unless `allow_secrets = true` is explicitly set.
- **4 GB VRAM friendly:** Configured for `qwen2.5-coder:3b` with streaming SSE output, text-JSON tool-call fallback, and automatic context-window trimming (`context_window = 4096`).
- **Interactive slash commands:** `/help`, `/status`, `/clear`, `/model <name>`, `/quit`.

## Quick Start (Local GPU with Ollama)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/aztanmoy07-tech/agent.git
   cd agent
   ```

2. **Install Ollama** and pull the 4 GB VRAM coding model:
   ```powershell
   winget install Ollama.Ollama
   ollama pull qwen2.5-coder:3b
   ```

3. **Create a virtual environment and install dependencies** (Python 3.11+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python -m pip install --config-settings editable_mode=compat -e .
   ```

4. **Verify GPU readiness and run tests:**
   ```powershell
   agent --check-gpu
   python -m unittest discover -s tests -v
   ```

5. **Run the agent:**
   ```powershell
   agent                                    # Interactive mode
   agent "Inspect agent/config.py"          # One-shot task
   agent --yes "Run the unit tests"         # Auto-approve shell commands
   agent --quiet "Search for load_config"   # Hide [tool] progress lines
   ```

## Using Anthropic Instead of Local GPU

Edit `agent.toml`:
```toml
[agent]
workspace = "."
provider = "anthropic"
model = "claude-sonnet-5-5"
```
Set `ANTHROPIC_API_KEY` in your environment, then run `agent`.

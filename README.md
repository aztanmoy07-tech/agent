# Local Coding Agent

A terminal-based AI coding assistant that runs locally on an NVIDIA GPU (via Ollama or any OpenAI-compatible runtime) or via the Anthropic Messages API.

## Features
- **Master + Specialized Multi-Agent Orchestration:** Master Agent delegates focused sub-tasks to `coding`, `testing`, `research`, `security`, `memory`, `office`, and `data` agents with scoped tool permissions.
- **Workspace-confined code & shell tools:** `list_dir`, `read_file` (with optional `start_line`/`end_line`), `search_files`, `write_file`, `edit_file`, `run_command` (risk-classified with confirmation prompt and timeout), `web_fetch`, and `system_info`.
- **Office, Document & Data tools:** `read_spreadsheet`, `write_spreadsheet`, `append_spreadsheet_rows` (`.xlsx`/`.csv` with formula support), `read_document` (`.docx`/`.pdf`/`.pptx`), `write_word_doc`, `append_word_doc` (`.docx`), and `create_presentation` (`.pptx`).
- **Persistent SQLite memory & audit trail:** `memory_save`, `memory_search`, `memory_delete` backed by `agent_memory.db`, plus timestamped JSONL action auditing in `agent_audit.jsonl`.
- **Universal Web Dashboard:** Launch `agent --dashboard` for a modern LLM Workbench UI (`http://127.0.0.1:8765`) with live model switching, Markdown chat, collapsible tool traces, Specialized Agents, Memory Centre, Security Audit Log, and GPU/VRAM monitor.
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

## IDE Integration (VS Code, Cursor, Windsurf & MCP)
- **MCP Server (works with any MCP-capable IDE):** Run `agent --mcp --config agent.toml`, or open this folder in VS Code where [.vscode/mcp.json](.vscode/mcp.json) is preconfigured to expose all agent tools (files, Excel/CSV, Word, PowerPoint, PDF, memory, system info).
- **VS Code Extension:** Open `integrations/vscode-extension` in VS Code and press `F5` (or copy it into `%USERPROFILE%\.vscode\extensions\universal-ai-agent-bridge`) for an embedded Dashboard sidebar and right-click commands (*Ask About Active File / Selection*, *Explain Selection*, *Generate Unit Tests*).
- **VS Code Tasks:** Preconfigured in [.vscode/tasks.json](.vscode/tasks.json) to start the dashboard, CLI, GPU check, or test suite from the Command Palette.

## Using Anthropic Instead of Local GPU

Edit `agent.toml`:
```toml
[agent]
workspace = "."
provider = "anthropic"
model = "claude-sonnet-5-5"
```
Set `ANTHROPIC_API_KEY` in your environment, then run `agent`.

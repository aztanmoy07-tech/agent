# Universal AI Agent — VS Code / Cursor Extension

Connects VS Code, Cursor, or Windsurf directly to your local GPU Universal AI Agent.

## Setup
1. Start the dashboard in a terminal:
   ```powershell
   agent --dashboard
   ```
2. Open `integrations/vscode-extension` in VS Code and press **`F5`** (Extension Development Host), **or** copy the folder into `%USERPROFILE%\.vscode\extensions\universal-ai-agent-bridge`.

## Features
- **Sidebar Workbench:** Opens the full Universal AI Agent dashboard inside the Activity Bar.
- **Right-click Editor Commands:**
  - *Ask About Active File / Selection*
  - *Explain Selection*
  - *Generate Unit Tests for Active File*
- Automatically attaches the active file path, line range, and selected code to `POST /api/chat`.

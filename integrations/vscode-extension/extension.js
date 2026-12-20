const http = require("http");
const https = require("https");
const path = require("path");
const vscode = require("vscode");

function getDashboardUrl() {
  return (
    vscode.workspace
      .getConfiguration("universalAgent")
      .get("dashboardUrl", "http://127.0.0.1:8765")
      .replace(/\/+$/, "")
  );
}

function getActiveContext() {
  const editor = vscode.window.activeTextEditor;
  if (!editor) {
    return null;
  }
  const relPath = vscode.workspace.asRelativePath(editor.document.uri, false);
  const selection = editor.selection;
  const selectedText = selection.isEmpty
    ? ""
    : editor.document.getText(selection);
  return {
    relPath,
    languageId: editor.document.languageId,
    startLine: selection.start.line + 1,
    endLine: selection.end.line + 1,
    selectedText,
  };
}

function postChat(task) {
  const baseUrl = getDashboardUrl();
  const target = new URL("/api/chat", baseUrl);
  const client = target.protocol === "https:" ? https : http;
  const body = JSON.stringify({ task });

  return new Promise((resolve, reject) => {
    const req = client.request(
      target,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(body),
        },
        timeout: 120000,
      },
      (res) => {
        let data = "";
        res.on("data", (chunk) => {
          data += chunk;
        });
        res.on("end", () => {
          try {
            resolve(JSON.parse(data));
          } catch (err) {
            reject(err);
          }
        });
      }
    );
    req.on("error", reject);
    req.write(body);
    req.end();
  });
}

function buildEmbedHtml(url) {
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    html, body, iframe { margin: 0; padding: 0; width: 100%; height: 100%; border: 0; background: #0b0d12; }
  </style>
</head>
<body>
  <iframe src="${url}" allow="clipboard-write"></iframe>
</body>
</html>`;
}

async function runWithContext(instruction, outputChannel) {
  const ctx = getActiveContext();
  if (!ctx) {
    vscode.window.showWarningMessage("Open a file in the editor first.");
    return;
  }

  let task = instruction.replace("{path}", ctx.relPath);
  if (ctx.selectedText) {
    task += `\n\nSelected lines ${ctx.startLine}-${ctx.endLine} in \`${ctx.relPath}\`:\n\`\`\`${ctx.languageId}\n${ctx.selectedText}\n\`\`\``;
  } else {
    task += `\n\nActive file: \`${ctx.relPath}\``;
  }

  outputChannel.show(true);
  outputChannel.appendLine(`\n=== Universal Agent ===`);
  outputChannel.appendLine(`Task: ${instruction.replace("{path}", ctx.relPath)}`);

  await vscode.window.withProgress(
    {
      location: vscode.ProgressLocation.Notification,
      title: "Universal Agent working...",
      cancellable: false,
    },
    async () => {
      try {
        const res = await postChat(task);
        outputChannel.appendLine(res.reply || res.output || res.error || "(No output)");
      } catch (err) {
        vscode.window.showErrorMessage(
          `Universal Agent dashboard unreachable at ${getDashboardUrl()}. Run: agent --dashboard`
        );
        outputChannel.appendLine(`ERROR: ${err.message}`);
      }
    }
  );
}

class DashboardSidebarProvider {
  resolveWebviewView(webviewView) {
    webviewView.webview.options = { enableScripts: true };
    webviewView.webview.html = buildEmbedHtml(getDashboardUrl());
  }
}

function activate(context) {
  const outputChannel = vscode.window.createOutputChannel("Universal AI Agent");

  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider(
      "universalAgent.sidebar",
      new DashboardSidebarProvider()
    )
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("universalAgent.openDashboard", () => {
      const panel = vscode.window.createWebviewPanel(
        "universalAgentDashboard",
        "Universal AI Agent",
        vscode.ViewColumn.Beside,
        { enableScripts: true, retainContextWhenHidden: true }
      );
      panel.webview.html = buildEmbedHtml(getDashboardUrl());
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("universalAgent.askSelection", async () => {
      const prompt = await vscode.window.showInputBox({
        prompt: "Ask Universal Agent about the active file / selection",
        placeHolder: "e.g. Refactor this function for readability",
      });
      if (prompt) {
        await runWithContext(prompt, outputChannel);
      }
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("universalAgent.explainSelection", () =>
      runWithContext("Explain what this code in {path} does clearly and concisely.", outputChannel)
    )
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("universalAgent.generateTests", () =>
      runWithContext(
        "Inspect {path} and create comprehensive unit tests in the tests/ directory.",
        outputChannel
      )
    )
  );
}

function deactivate() {}

module.exports = { activate, deactivate };

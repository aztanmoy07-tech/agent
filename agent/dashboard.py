from __future__ import annotations

from dataclasses import asdict, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.parse

from agent.audit import AuditLogger
from agent.config import Config
from agent.llm import LLMBackend, create_backend
from agent.loop import run_task
from agent.memory import MemoryStore
from agent.orchestrator import SPECIALIZED_AGENTS
from agent.sessions import SessionStore
from agent.tools.device import get_system_info


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Universal AI Agent — Workbench</title>
  <style>
    :root {
      --bg: #0b0d12;
      --sidebar: #0f1219;
      --surface: #141822;
      --surface-2: #1a2030;
      --border: #252d40;
      --text: #eef2ff;
      --text-soft: #b8c2db;
      --muted: #7d89a6;
      --accent: #6c8cff;
      --accent-hover: #839eff;
      --accent-soft: rgba(108, 140, 255, 0.14);
      --ok: #34d399;
      --ok-soft: rgba(52, 211, 153, 0.14);
      --warn: #fbbf24;
      --warn-soft: rgba(251, 191, 36, 0.14);
      --err: #f87171;
      --err-soft: rgba(248, 113, 113, 0.14);
      --radius: 12px;
      --font-sans: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", "Cascadia Code", ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; }
    body {
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--text);
      display: flex;
      overflow: hidden;
      font-size: 14px;
      line-height: 1.5;
    }

    /* Sidebar */
    .sidebar {
      width: 248px;
      flex-shrink: 0;
      background: var(--sidebar);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      padding: 14px;
      gap: 14px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 4px 6px;
    }
    .brand-icon {
      width: 30px;
      height: 30px;
      border-radius: 9px;
      background: linear-gradient(135deg, #6c8cff 0%, #9b7bff 100%);
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 14px;
      color: #fff;
      box-shadow: 0 4px 16px rgba(108, 140, 255, 0.28);
    }
    .brand-title { font-weight: 650; font-size: 14px; letter-spacing: -0.01em; }
    .brand-sub { font-size: 11px; color: var(--muted); }

    .new-chat-btn {
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 9px 12px;
      border-radius: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      font: inherit;
      font-weight: 550;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }
    .new-chat-btn:hover { background: var(--surface-2); border-color: #35415e; }

    .nav { display: flex; flex-direction: column; gap: 3px; }
    .nav-btn {
      width: 100%;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 9px 10px;
      border-radius: 9px;
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-soft);
      font: inherit;
      font-weight: 500;
      cursor: pointer;
      text-align: left;
      transition: all 0.12s;
    }
    .nav-btn:hover { background: var(--surface); color: var(--text); }
    .nav-btn.active {
      background: var(--accent-soft);
      color: var(--text);
      border-color: rgba(108, 140, 255, 0.3);
    }
    .nav-icon { width: 18px; text-align: center; opacity: 0.9; font-size: 14px; }
    .nav-count {
      margin-left: auto;
      font-size: 11px;
      color: var(--muted);
      background: var(--surface-2);
      padding: 1px 7px;
      border-radius: 999px;
    }

    .sidebar-footer {
      border-top: 1px solid var(--border);
      padding-top: 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
    }
    .recent-wrap {
      border-top: 1px solid var(--border);
      padding-top: 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      min-height: 0;
      flex: 1;
      overflow: hidden;
    }
    .recent-title {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      padding: 0 6px;
    }
    .recent-list {
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 2px;
      flex: 1;
    }
    .recent-item {
      display: flex;
      align-items: center;
      gap: 6px;
      border-radius: 8px;
      padding: 6px 8px;
      color: var(--text-soft);
      font-size: 12.5px;
      cursor: pointer;
      border: 1px solid transparent;
    }
    .recent-item:hover { background: var(--surface); color: var(--text); }
    .recent-item.active { background: var(--surface-2); color: var(--text); border-color: var(--border); }
    .recent-item span { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .recent-del {
      background: transparent;
      border: none;
      color: var(--muted);
      cursor: pointer;
      font-size: 14px;
      line-height: 1;
      padding: 0 3px;
      opacity: 0;
    }
    .recent-item:hover .recent-del { opacity: 1; }
    .recent-del:hover { color: var(--err); }
    .gpu-mini {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
    }
    .gpu-mini-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 6px;
      font-size: 11px;
      color: var(--text-soft);
    }
    .bar {
      height: 6px;
      border-radius: 999px;
      background: #0b0d12;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .bar-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), var(--ok));
      transition: width 0.35s ease;
    }
    .bar-fill.warn { background: linear-gradient(90deg, var(--warn), var(--err)); }

    /* Main Shell */
    .main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
      height: 100vh;
    }
    .topbar {
      height: 58px;
      flex-shrink: 0;
      border-bottom: 1px solid var(--border);
      padding: 0 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: rgba(11, 13, 18, 0.85);
      backdrop-filter: blur(10px);
    }
    .topbar-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
    .model-picker {
      display: flex;
      align-items: center;
      gap: 8px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 5px 10px;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--muted);
      flex-shrink: 0;
    }
    .dot.ok { background: var(--ok); box-shadow: 0 0 8px rgba(52, 211, 153, 0.7); }
    .dot.err { background: var(--err); box-shadow: 0 0 8px rgba(248, 113, 113, 0.7); }
    .model-picker select {
      background: transparent;
      border: none;
      color: var(--text);
      font: inherit;
      font-weight: 600;
      font-size: 13px;
      outline: none;
      cursor: pointer;
      max-width: 240px;
    }
    .model-picker select option { background: var(--surface); color: var(--text); }
    .provider-tag {
      font-size: 11px;
      color: var(--muted);
      background: var(--surface-2);
      padding: 2px 7px;
      border-radius: 6px;
      font-family: var(--font-mono);
    }
    .topbar-right { display: flex; align-items: center; gap: 8px; }
    .pill {
      font-size: 12px;
      color: var(--text-soft);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 4px 10px;
      white-space: nowrap;
    }
    .icon-btn {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text-soft);
      border-radius: 8px;
      padding: 6px 10px;
      font: inherit;
      font-size: 12px;
      cursor: pointer;
    }
    .icon-btn:hover { background: var(--surface-2); color: var(--text); }

    /* Views */
    .view {
      display: none;
      flex: 1;
      min-height: 0;
      overflow-y: auto;
    }
    .view.active { display: flex; flex-direction: column; }

    /* Chat View */
    .chat-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 24px 20px 16px;
    }
    .chat-inner {
      max-width: 820px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .welcome {
      text-align: center;
      padding: 48px 16px 12px;
    }
    .welcome h2 {
      margin: 0 0 8px;
      font-size: 24px;
      font-weight: 650;
      letter-spacing: -0.02em;
    }
    .welcome p { margin: 0 auto 24px; color: var(--muted); max-width: 480px; }
    .starters {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      text-align: left;
      max-width: 680px;
      margin: 0 auto;
    }
    .starter {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 13px 14px;
      cursor: pointer;
      color: var(--text);
      font: inherit;
      text-align: left;
      transition: border-color 0.15s, background 0.15s, transform 0.1s;
    }
    .starter:hover {
      background: var(--surface-2);
      border-color: rgba(108, 140, 255, 0.45);
      transform: translateY(-1px);
    }
    .starter strong { display: block; font-size: 13px; margin-bottom: 3px; }
    .starter small { color: var(--muted); font-size: 12px; }

    .msg { display: flex; gap: 12px; align-items: flex-start; }
    .msg.user { justify-content: flex-end; }
    .avatar {
      width: 28px;
      height: 28px;
      border-radius: 8px;
      display: grid;
      place-items: center;
      font-size: 12px;
      font-weight: 700;
      flex-shrink: 0;
      background: linear-gradient(135deg, #6c8cff 0%, #9b7bff 100%);
      color: #fff;
      margin-top: 2px;
    }
    .bubble {
      max-width: 100%;
      min-width: 0;
      border-radius: 14px;
      padding: 12px 15px;
      word-wrap: break-word;
    }
    .msg.user .bubble {
      background: var(--surface-2);
      border: 1px solid var(--border);
      max-width: 78%;
      white-space: pre-wrap;
    }
    .msg.assistant .bubble {
      background: transparent;
      padding: 2px 0;
      flex: 1;
    }
    .msg-meta {
      margin-top: 6px;
      font-size: 11px;
      color: var(--muted);
      display: flex;
      gap: 10px;
      align-items: center;
    }
    .tools-box {
      margin-bottom: 8px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }
    .tools-box summary {
      padding: 7px 11px;
      font-size: 12px;
      color: var(--text-soft);
      cursor: pointer;
      user-select: none;
      list-style: none;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .tools-box summary::-webkit-details-marker { display: none; }
    .tools-box summary:hover { background: var(--surface-2); }
    .tool-chip {
      padding: 6px 11px;
      border-top: 1px solid var(--border);
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--text-soft);
      white-space: pre-wrap;
      word-break: break-all;
    }

    /* Markdown inside assistant bubble */
    .md p { margin: 0 0 10px; }
    .md p:last-child { margin-bottom: 0; }
    .md ul, .md ol { margin: 6px 0 10px 20px; padding: 0; }
    .md li { margin: 3px 0; }
    .md h1, .md h2, .md h3 { margin: 12px 0 6px; font-weight: 650; }
    .md h3 { font-size: 14px; }
    .md h2 { font-size: 16px; }
    .md h1 { font-size: 18px; }
    .md code {
      font-family: var(--font-mono);
      font-size: 12.5px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 1px 5px;
      color: #c7d6ff;
    }
    .code-wrap {
      margin: 10px 0;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      background: #080a0f;
    }
    .code-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 5px 10px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      font-size: 11px;
      color: var(--muted);
      font-family: var(--font-mono);
    }
    .copy-btn {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text-soft);
      border-radius: 6px;
      padding: 2px 8px;
      font: inherit;
      font-size: 11px;
      cursor: pointer;
    }
    .copy-btn:hover { color: var(--text); background: var(--surface-2); }
    .code-wrap pre {
      margin: 0;
      padding: 12px;
      overflow-x: auto;
      font-family: var(--font-mono);
      font-size: 12.5px;
      line-height: 1.5;
      color: #d9e2ff;
    }
    .code-wrap pre code { background: none; border: none; padding: 0; color: inherit; }

    .typing {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
      font-size: 13px;
    }
    .typing-dots span {
      display: inline-block;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--accent);
      animation: pulse 1.2s infinite ease-in-out;
    }
    .typing-dots span:nth-child(2) { animation-delay: 0.18s; }
    .typing-dots span:nth-child(3) { animation-delay: 0.36s; }
    @keyframes pulse {
      0%, 80%, 100% { opacity: 0.25; transform: scale(0.85); }
      40% { opacity: 1; transform: scale(1.05); }
    }

    /* Composer */
    .composer-wrap {
      flex-shrink: 0;
      padding: 10px 20px 18px;
      background: linear-gradient(180deg, rgba(11,13,18,0) 0%, var(--bg) 32%);
    }
    .composer {
      max-width: 820px;
      margin: 0 auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 10px 12px 10px 14px;
      box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
      transition: border-color 0.15s;
    }
    .composer:focus-within { border-color: rgba(108, 140, 255, 0.55); }
    .composer textarea {
      width: 100%;
      border: none;
      background: transparent;
      color: var(--text);
      font: inherit;
      font-size: 14px;
      resize: none;
      outline: none;
      min-height: 24px;
      max-height: 180px;
      line-height: 1.5;
    }
    .composer-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 8px;
      gap: 10px;
    }
    .role-select {
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text-soft);
      border-radius: 8px;
      padding: 4px 8px;
      font: inherit;
      font-size: 12px;
      cursor: pointer;
    }
    .composer-hint { font-size: 11px; color: var(--muted); }
    .send-btn {
      background: var(--accent);
      border: none;
      color: #fff;
      border-radius: 10px;
      padding: 7px 14px;
      font: inherit;
      font-weight: 600;
      font-size: 13px;
      cursor: pointer;
      transition: background 0.15s, opacity 0.15s;
    }
    .send-btn:hover { background: var(--accent-hover); }
    .send-btn:disabled { opacity: 0.45; cursor: not-allowed; }

    /* Content Pages (Agents, Memory, Security, System) */
    .page {
      max-width: 1040px;
      width: 100%;
      margin: 0 auto;
      padding: 24px 20px 36px;
    }
    .page-head {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      margin-bottom: 18px;
      gap: 12px;
      flex-wrap: wrap;
    }
    .page-head h2 { margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.01em; }
    .page-head p { margin: 4px 0 0; color: var(--muted); font-size: 13px; }

    .grid-cards {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
      gap: 14px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px;
    }
    .card h3 { margin: 0 0 6px; font-size: 15px; display: flex; align-items: center; justify-content: space-between; }
    .card p { margin: 0 0 12px; color: var(--text-soft); font-size: 13px; }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
    .chip {
      font-size: 11px;
      font-family: var(--font-mono);
      padding: 2px 7px;
      border-radius: 6px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text-soft);
    }

    .form-bar {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    .input {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 9px;
      padding: 8px 11px;
      font: inherit;
      font-size: 13px;
      outline: none;
    }
    .input:focus { border-color: rgba(108, 140, 255, 0.55); }
    .input.grow { flex: 1; min-width: 180px; }

    .filter-pills { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 14px; }
    .filter-pill {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text-soft);
      border-radius: 999px;
      padding: 5px 12px;
      font: inherit;
      font-size: 12px;
      cursor: pointer;
    }
    .filter-pill.active {
      background: var(--accent-soft);
      border-color: rgba(108, 140, 255, 0.4);
      color: var(--text);
    }

    .stack { display: flex; flex-direction: column; gap: 8px; }
    .row-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
    }
    .row-card small { color: var(--muted); display: block; margin-top: 3px; font-size: 12px; }
    .badge {
      display: inline-block;
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .badge.low, .badge.ok { background: var(--ok-soft); color: var(--ok); }
    .badge.medium, .badge.warn { background: var(--warn-soft); color: var(--warn); }
    .badge.high, .badge.blocked, .badge.error { background: var(--err-soft); color: var(--err); }
    .badge.scope { background: var(--accent-soft); color: #a8bcff; }

    .btn-ghost {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text-soft);
      border-radius: 8px;
      padding: 5px 10px;
      font: inherit;
      font-size: 12px;
      cursor: pointer;
    }
    .btn-ghost:hover { background: var(--surface-2); color: var(--text); }
    .btn-danger:hover { border-color: var(--err); color: var(--err); background: var(--err-soft); }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
    }
    .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-value { font-size: 20px; font-weight: 650; margin: 4px 0 6px; }
    .kpi-sub { font-size: 12px; color: var(--text-soft); }

    .raw-pre {
      margin: 0;
      font-family: var(--font-mono);
      font-size: 12px;
      white-space: pre-wrap;
      color: var(--text-soft);
      background: #080a0f;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }

    .empty {
      text-align: center;
      color: var(--muted);
      padding: 28px;
      background: var(--surface);
      border: 1px dashed var(--border);
      border-radius: var(--radius);
    }

    .toast {
      position: fixed;
      bottom: 22px;
      right: 22px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 9px 14px;
      border-radius: 10px;
      font-size: 13px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
      opacity: 0;
      transform: translateY(8px);
      pointer-events: none;
      transition: opacity 0.2s, transform 0.2s;
      z-index: 50;
    }
    .toast.show { opacity: 1; transform: translateY(0); }

    @media (max-width: 860px) {
      .sidebar { width: 68px; padding: 10px 8px; }
      .brand-text, .nav-label, .nav-count, .recent-wrap, .sidebar-footer { display: none; }
      .nav-btn { justify-content: center; padding: 10px; }
      .new-chat-btn .label { display: none; }
      .starters { grid-template-columns: 1fr; }
      .pill.ctx-pill { display: none; }
    }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-icon">U</div>
      <div class="brand-text">
        <div class="brand-title">Universal Agent</div>
        <div class="brand-sub">Local LLM Workbench</div>
      </div>
    </div>

    <button class="new-chat-btn" id="new-chat-btn" type="button" title="Start a new chat">
      <span>+</span><span class="label">New Chat</span>
    </button>

    <nav class="nav" aria-label="Dashboard sections">
      <button class="nav-btn active" data-view="chat" type="button">
        <span class="nav-icon">&#128172;</span>
        <span class="nav-label">Chat</span>
      </button>
      <button class="nav-btn" data-view="agents" type="button">
        <span class="nav-icon">&#129302;</span>
        <span class="nav-label">Agents</span>
        <span class="nav-count" id="nav-agents-count">0</span>
      </button>
      <button class="nav-btn" data-view="memory" type="button">
        <span class="nav-icon">&#129504;</span>
        <span class="nav-label">Memory</span>
        <span class="nav-count" id="nav-mem-count">0</span>
      </button>
      <button class="nav-btn" data-view="security" type="button">
        <span class="nav-icon">&#128737;</span>
        <span class="nav-label">Security</span>
        <span class="nav-count" id="nav-audit-count">0</span>
      </button>
      <button class="nav-btn" data-view="system" type="button">
        <span class="nav-icon">&#9881;</span>
        <span class="nav-label">System &amp; GPU</span>
      </button>
    </nav>

    <div class="recent-wrap">
      <div class="recent-title">Recent Chats</div>
      <div class="recent-list" id="recent-list"></div>
    </div>

    <div class="sidebar-footer">
      <div class="gpu-mini">
        <div class="gpu-mini-row">
          <span id="mini-gpu-name">GPU Monitor</span>
          <span id="mini-gpu-vram">--</span>
        </div>
        <div class="bar"><div class="bar-fill" id="mini-vram-bar"></div></div>
      </div>
      <div id="workspace-path" style="word-break:break-all; font-family:var(--font-mono); font-size:11px;"></div>
    </div>
  </aside>

  <div class="main">
    <header class="topbar">
      <div class="topbar-left">
        <div class="model-picker" title="Switch active LLM model">
          <span class="dot" id="health-dot"></span>
          <select id="model-select" aria-label="Select LLM model"></select>
          <span class="provider-tag" id="provider-tag">local_gpu</span>
        </div>
      </div>
      <div class="topbar-right">
        <span class="pill ctx-pill" id="ctx-pill">Context: 0 msgs</span>
        <button class="icon-btn" id="refresh-btn" type="button">Refresh</button>
      </div>
    </header>

    <!-- Chat View -->
    <section class="view active" id="view-chat">
      <div class="chat-scroll" id="chat-scroll">
        <div class="chat-inner" id="chat-messages">
          <div class="welcome" id="welcome-screen">
            <h2>How can I help today?</h2>
            <p>Ask the Master Agent to inspect files, write code, run tests, check your GPU, recall memory, or delegate to a specialized agent.</p>
            <div class="starters">
              <button class="starter" type="button" data-prompt="Check my GPU and OS using system_info and summarize health">
                <strong>System &amp; GPU Check</strong>
                <small>Inspect VRAM, temperature, CPU cores, and disk space</small>
              </button>
              <button class="starter" type="button" data-prompt="List the top-level files in this project and explain the architecture">
                <strong>Explore Workspace</strong>
                <small>List files and summarize how the agent is structured</small>
              </button>
              <button class="starter" type="button" data-prompt="Delegate a security review of agent/safety.py to the security agent">
                <strong>Security Audit</strong>
                <small>Delegate path &amp; secret checks to the security agent</small>
              </button>
              <button class="starter" type="button" data-prompt="Search memory for all saved project facts and summarize them">
                <strong>Recall Memory</strong>
                <small>Query persistent SQLite memory across scopes</small>
              </button>
            </div>
          </div>
        </div>
      </div>

      <div class="composer-wrap">
        <form class="composer" id="chat-form">
          <textarea id="chat-input" rows="1" placeholder="Message Universal Agent... (Enter to send, Shift+Enter for new line)"></textarea>
          <div class="composer-bar">
            <div style="display:flex; align-items:center; gap:8px;">
              <select class="role-select" id="role-select" title="Choose Master Agent or delegate to a specialist">
                <option value="">Master Agent</option>
                <option value="coding">@coding</option>
                <option value="testing">@testing</option>
                <option value="research">@research</option>
                <option value="security">@security</option>
                <option value="memory">@memory</option>
                <option value="office">@office</option>
                <option value="data">@data</option>
              </select>
              <span class="composer-hint" id="composer-hint">Local GPU ready</span>
            </div>
            <button class="send-btn" id="send-btn" type="submit">Send &#8593;</button>
          </div>
        </form>
      </div>
    </section>

    <!-- Agents View -->
    <section class="view" id="view-agents">
      <div class="page">
        <div class="page-head">
          <div>
            <h2>Specialized Agents</h2>
            <p>Each agent runs in an isolated sub-loop with scoped tool permissions.</p>
          </div>
        </div>
        <div class="grid-cards" id="agents-grid"></div>
      </div>
    </section>

    <!-- Memory View -->
    <section class="view" id="view-memory">
      <div class="page">
        <div class="page-head">
          <div>
            <h2>Memory Centre</h2>
            <p>Persistent SQLite memory separated by project, preferences, lessons, and knowledge.</p>
          </div>
        </div>
        <form class="form-bar" id="mem-form">
          <input class="input" id="mem-key" placeholder="Key (e.g. stack)" style="max-width:170px;" required />
          <input class="input grow" id="mem-val" placeholder="Fact, preference, or lesson to remember..." required />
          <select class="input" id="mem-scope">
            <option value="project">project</option>
            <option value="preferences">preferences</option>
            <option value="lessons">lessons</option>
            <option value="knowledge">knowledge</option>
          </select>
          <button class="send-btn" type="submit">Save Memory</button>
        </form>
        <div class="form-bar">
          <input class="input grow" id="mem-search" placeholder="Search memories..." />
        </div>
        <div class="filter-pills" id="mem-scope-filters">
          <button class="filter-pill active" data-scope="" type="button">All</button>
          <button class="filter-pill" data-scope="project" type="button">project</button>
          <button class="filter-pill" data-scope="preferences" type="button">preferences</button>
          <button class="filter-pill" data-scope="lessons" type="button">lessons</button>
          <button class="filter-pill" data-scope="knowledge" type="button">knowledge</button>
        </div>
        <div class="stack" id="mem-list"></div>
      </div>
    </section>

    <!-- Security Audit View -->
    <section class="view" id="view-security">
      <div class="page">
        <div class="page-head">
          <div>
            <h2>Security Audit Log</h2>
            <p>Timestamped record of every tool execution and agent delegation with risk classification.</p>
          </div>
        </div>
        <div class="filter-pills" id="audit-risk-filters">
          <button class="filter-pill active" data-risk="" type="button">All Risks</button>
          <button class="filter-pill" data-risk="low" type="button">Low</button>
          <button class="filter-pill" data-risk="medium" type="button">Medium</button>
          <button class="filter-pill" data-risk="high" type="button">High</button>
        </div>
        <div class="stack" id="audit-list"></div>
      </div>
    </section>

    <!-- System & GPU View -->
    <section class="view" id="view-system">
      <div class="page">
        <div class="page-head">
          <div>
            <h2>System &amp; GPU Monitor</h2>
            <p>Live hardware telemetry and backend connection health.</p>
          </div>
        </div>
        <div class="kpi-grid" id="kpi-grid"></div>
        <div class="card">
          <h3><span>Backend Health &amp; Telemetry</span><span class="badge ok" id="sys-health-badge">Checking</span></h3>
          <p id="sys-health-msg">Checking configured LLM backend...</p>
          <pre class="raw-pre" id="sys-raw">Loading...</pre>
        </div>
      </div>
    </section>
  </div>

  <div class="toast" id="toast" role="status"></div>

  <script>
    const state = {
      view: 'chat',
      memScope: '',
      auditRisk: '',
      allAudits: [],
      sending: false,
      currentModel: '',
      models: [],
      sessionId: null
    };

    const $ = (id) => document.getElementById(id);

    function escapeHtml(str) {
      return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    let toastTimer = null;
    function showToast(msg) {
      const el = $('toast');
      el.textContent = msg;
      el.classList.add('show');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => el.classList.remove('show'), 2400);
    }

    function renderMarkdown(text) {
      const codeBlocks = [];
      let safe = escapeHtml(text).replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
        const idx = codeBlocks.length;
        const label = lang || 'text';
        codeBlocks.push(
          `<div class="code-wrap"><div class="code-head"><span>${label}</span>` +
          `<button class="copy-btn" type="button" data-copy-idx="${idx}">Copy</button></div>` +
          `<pre><code>${code.replace(/\n$/, '')}</code></pre></div>`
        );
        return `@@CODE_${idx}@@`;
      });

      const lines = safe.split('\n');
      let html = '';
      let inUl = false;
      let inOl = false;
      const closeLists = () => {
        if (inUl) { html += '</ul>'; inUl = false; }
        if (inOl) { html += '</ol>'; inOl = false; }
      };

      const inlineFmt = (s) => s
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/\*([^*]+)\*/g, '<em>$1</em>');

      for (const line of lines) {
        if (/^@@CODE_\d+@@$/.test(line.trim())) {
          closeLists();
          html += line.trim();
        } else if (/^###\s+/.test(line)) {
          closeLists();
          html += `<h3>${inlineFmt(line.replace(/^###\s+/, ''))}</h3>`;
        } else if (/^##\s+/.test(line)) {
          closeLists();
          html += `<h2>${inlineFmt(line.replace(/^##\s+/, ''))}</h2>`;
        } else if (/^#\s+/.test(line)) {
          closeLists();
          html += `<h1>${inlineFmt(line.replace(/^#\s+/, ''))}</h1>`;
        } else if (/^[-*]\s+/.test(line.trim())) {
          if (inOl) { html += '</ol>'; inOl = false; }
          if (!inUl) { html += '<ul>'; inUl = true; }
          html += `<li>${inlineFmt(line.trim().replace(/^[-*]\s+/, ''))}</li>`;
        } else if (/^\d+\.\s+/.test(line.trim())) {
          if (inUl) { html += '</ul>'; inUl = false; }
          if (!inOl) { html += '<ol>'; inOl = true; }
          html += `<li>${inlineFmt(line.trim().replace(/^\d+\.\s+/, ''))}</li>`;
        } else if (!line.trim()) {
          closeLists();
        } else {
          closeLists();
          html += `<p>${inlineFmt(line)}</p>`;
        }
      }
      closeLists();

      const container = document.createElement('div');
      container.className = 'md';
      container.innerHTML = html.replace(/@@CODE_(\d+)@@/g, (_, i) => codeBlocks[Number(i)]);
      container.querySelectorAll('[data-copy-idx]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const code = btn.closest('.code-wrap').querySelector('code').textContent;
          navigator.clipboard?.writeText(code).then(() => {
            btn.textContent = 'Copied';
            setTimeout(() => { btn.textContent = 'Copy'; }, 1400);
          });
        });
      });
      return container;
    }

    function switchView(viewName) {
      state.view = viewName;
      document.querySelectorAll('.nav-btn').forEach((b) => {
        b.classList.toggle('active', b.dataset.view === viewName);
      });
      document.querySelectorAll('.view').forEach((v) => {
        v.classList.toggle('active', v.id === 'view-' + viewName);
      });
    }

    document.querySelectorAll('.nav-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchView(btn.dataset.view));
    });

    async function loadModels(currentModel) {
      try {
        const data = await (await fetch('/api/models')).json();
        const list = Array.isArray(data.models) && data.models.length ? data.models : [currentModel];
        if (currentModel && !list.includes(currentModel)) list.unshift(currentModel);
        state.models = list;
        state.currentModel = currentModel || data.current;
        const select = $('model-select');
        select.innerHTML = list.map((m) =>
          `<option value="${escapeHtml(m)}" ${m === state.currentModel ? 'selected' : ''}>${escapeHtml(m)}</option>`
        ).join('');
      } catch (_err) {
        $('model-select').innerHTML = `<option>${escapeHtml(currentModel || 'model')}</option>`;
      }
    }

    $('model-select').addEventListener('change', async (ev) => {
      const nextModel = ev.target.value;
      const resp = await fetch('/api/model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: nextModel })
      });
      const data = await resp.json();
      if (resp.ok) {
        showToast(`Switched model to ${data.model}`);
        refreshStatus();
      } else {
        showToast(data.error || 'Failed to switch model');
      }
    });

    async function refreshStatus() {
      const status = await (await fetch('/api/status')).json();
      $('provider-tag').textContent = status.provider;
      $('health-dot').className = 'dot ' + (status.health_ok ? 'ok' : 'err');
      $('ctx-pill').textContent = `Context: ${status.message_count ?? 0} msgs · ${status.context_window ?? 4096} tok`;
      $('composer-hint').textContent = status.health_ok ? `${status.model} ready` : 'Backend unreachable';
      $('workspace-path').textContent = status.workspace || '';
      $('nav-agents-count').textContent = (status.agents || []).length;

      await loadModels(status.model);

      // Agents grid
      $('agents-grid').innerHTML = (status.agents || []).map((a) => `
        <div class="card">
          <h3><span>${escapeHtml(a.role)}</span><span class="badge scope">specialist</span></h3>
          <p>${escapeHtml(a.description)}</p>
          <div class="chips">${(a.tools || []).map((t) => `<span class="chip">${escapeHtml(t)}</span>`).join('')}</div>
          <button class="btn-ghost" type="button" data-use-role="${escapeHtml(a.role)}">Use @${escapeHtml(a.role)} in Chat</button>
        </div>
      `).join('');
      $('agents-grid').querySelectorAll('[data-use-role]').forEach((btn) => {
        btn.addEventListener('click', () => {
          $('role-select').value = btn.dataset.useRole;
          switchView('chat');
          $('chat-input').focus();
        });
      });

      // GPU Mini & System KPI cards
      const m = status.metrics || {};
      const g = m.gpu || null;
      if (g) {
        const pct = g.vram_total_mib > 0 ? Math.round((g.vram_used_mib / g.vram_total_mib) * 100) : 0;
        $('mini-gpu-name').textContent = g.name.replace('NVIDIA GeForce ', '');
        $('mini-gpu-vram').textContent = `${g.vram_used_mib}/${g.vram_total_mib} MiB`;
        const bar = $('mini-vram-bar');
        bar.style.width = `${pct}%`;
        bar.className = 'bar-fill' + (pct > 85 ? ' warn' : '');
      } else {
        $('mini-gpu-name').textContent = 'GPU';
        $('mini-gpu-vram').textContent = 'N/A';
      }

      const kpis = [];
      if (g) {
        const vramPct = g.vram_total_mib > 0 ? Math.round((g.vram_used_mib / g.vram_total_mib) * 100) : 0;
        kpis.push(`
          <div class="kpi">
            <div class="kpi-label">GPU VRAM</div>
            <div class="kpi-value">${g.vram_used_mib} / ${g.vram_total_mib} MiB</div>
            <div class="bar"><div class="bar-fill ${vramPct > 85 ? 'warn' : ''}" style="width:${vramPct}%"></div></div>
          </div>
          <div class="kpi">
            <div class="kpi-label">GPU Load / Temp</div>
            <div class="kpi-value">${g.util_pct}% · ${g.temp_c}°C</div>
            <div class="kpi-sub">${escapeHtml(g.name)}</div>
          </div>
        `);
      }
      kpis.push(`
        <div class="kpi">
          <div class="kpi-label">CPU &amp; Runtime</div>
          <div class="kpi-value">${escapeHtml(m.cpu_cores ?? '?')} cores</div>
          <div class="kpi-sub">${escapeHtml(m.os || '')} · Python ${escapeHtml(m.python || '')}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Workspace Disk</div>
          <div class="kpi-value">${m.disk_free_gb ?? '?'} GB free</div>
          <div class="kpi-sub">of ${m.disk_total_gb ?? '?'} GB total</div>
        </div>
      `);
      $('kpi-grid').innerHTML = kpis.join('');
      const hb = $('sys-health-badge');
      hb.textContent = status.health_ok ? 'Online' : 'Offline';
      hb.className = 'badge ' + (status.health_ok ? 'ok' : 'error');
      $('sys-health-msg').textContent = status.health_message || '';
      $('sys-raw').textContent = status.system_info || '';
    }

    async function refreshMemories() {
      const q = $('mem-search').value.trim();
      const params = new URLSearchParams();
      if (q) params.set('q', q);
      if (state.memScope) params.set('scope', state.memScope);
      const mems = await (await fetch('/api/memories?' + params.toString())).json();
      $('nav-mem-count').textContent = mems.length;
      if (!mems.length) {
        $('mem-list').innerHTML = '<div class="empty">No matching memories found.</div>';
        return;
      }
      $('mem-list').innerHTML = mems.map((m) => `
        <div class="row-card">
          <div style="min-width:0;">
            <div><span class="badge scope">${escapeHtml(m.scope)}</span> <strong>${escapeHtml(m.key)}</strong></div>
            <div style="margin-top:4px; color:var(--text-soft);">${escapeHtml(m.content)}</div>
            <small>${escapeHtml(m.updated_at || '')}</small>
          </div>
          <button class="btn-ghost btn-danger" type="button" data-del-key="${escapeHtml(m.key)}" data-del-scope="${escapeHtml(m.scope)}">Delete</button>
        </div>
      `).join('');
      $('mem-list').querySelectorAll('[data-del-key]').forEach((btn) => {
        btn.addEventListener('click', async () => {
          await fetch('/api/memories/delete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ key: btn.dataset.delKey, scope: btn.dataset.delScope })
          });
          showToast(`Deleted memory "${btn.dataset.delKey}"`);
          refreshMemories();
        });
      });
    }

    function renderAudits() {
      const filtered = state.auditRisk
        ? state.allAudits.filter((e) => e.risk === state.auditRisk)
        : state.allAudits;
      if (!filtered.length) {
        $('audit-list').innerHTML = '<div class="empty">No audit events match this filter.</div>';
        return;
      }
      $('audit-list').innerHTML = filtered.map((e) => {
        const detail = e.details && Object.keys(e.details).length
          ? JSON.stringify(e.details)
          : '';
        return `
          <div class="row-card">
            <div style="min-width:0; flex:1;">
              <div>
                <strong>${escapeHtml(e.action)}</strong>
                <span class="badge ${escapeHtml(e.risk)}">${escapeHtml(e.risk)}</span>
                <span class="badge ${escapeHtml(e.status)}">${escapeHtml(e.status)}</span>
              </div>
              ${detail ? `<small style="font-family:var(--font-mono); word-break:break-all;">${escapeHtml(detail)}</small>` : ''}
              <small>actor: ${escapeHtml(e.actor || 'agent')} · ${escapeHtml(e.timestamp || '')}</small>
            </div>
          </div>
        `;
      }).join('');
    }

    async function refreshAudits() {
      state.allAudits = await (await fetch('/api/audit')).json();
      $('nav-audit-count').textContent = state.allAudits.length;
      renderAudits();
    }

    async function refreshSessions() {
      const sessions = await (await fetch('/api/sessions')).json();
      const el = $('recent-list');
      if (!sessions.length) {
        el.innerHTML = '<div style="font-size:11.5px; color:var(--muted); padding:4px 6px;">No saved chats yet</div>';
        return;
      }
      el.innerHTML = sessions.map((s) => `
        <div class="recent-item ${s.id === state.sessionId ? 'active' : ''}" data-sid="${escapeHtml(s.id)}" title="${escapeHtml(s.title)}">
          <span>${escapeHtml(s.title)}</span>
          <button class="recent-del" type="button" data-del-sid="${escapeHtml(s.id)}" title="Delete chat">&times;</button>
        </div>
      `).join('');
      el.querySelectorAll('[data-sid]').forEach((item) => {
        item.addEventListener('click', (ev) => {
          if (ev.target.dataset.delSid) return;
          loadSession(item.dataset.sid);
        });
      });
      el.querySelectorAll('[data-del-sid]').forEach((btn) => {
        btn.addEventListener('click', async (ev) => {
          ev.stopPropagation();
          const sid = btn.dataset.delSid;
          await fetch('/api/sessions/delete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: sid })
          });
          if (state.sessionId === sid) {
            state.sessionId = null;
            $('chat-messages').innerHTML = `<div class="welcome" id="welcome-screen"><h2>How can I help today?</h2><p>Chat deleted. Start a new conversation anytime.</p></div>`;
          }
          showToast('Chat deleted');
          refreshSessions();
        });
      });
    }

    async function loadSession(sessionId) {
      const data = await (await fetch('/api/sessions/' + encodeURIComponent(sessionId))).json();
      if (!data || data.error) {
        showToast(data.error || 'Could not load chat');
        return;
      }
      state.sessionId = data.id;
      const box = $('chat-messages');
      box.innerHTML = '';
      for (const msg of (data.messages || [])) {
        if (msg.role === 'user') {
          appendUserMessage(msg.text || '');
        } else {
          const row = document.createElement('div');
          row.className = 'msg assistant';
          row.innerHTML = `<div class="avatar">AI</div><div class="bubble"></div>`;
          box.appendChild(row);
          populateAssistantRow(row, { reply: msg.text, tools: msg.tools || [] }, (msg.elapsed_ms || 0) / 1000);
        }
      }
      if (!box.children.length) {
        box.innerHTML = `<div class="welcome" id="welcome-screen"><h2>Empty chat</h2><p>Send a message to continue.</p></div>`;
      }
      switchView('chat');
      refreshSessions();
      refreshStatus();
    }

    async function refreshAll() {
      await Promise.all([refreshStatus(), refreshMemories(), refreshAudits(), refreshSessions()]);
    }

    function appendUserMessage(text) {
      const welcome = $('welcome-screen');
      if (welcome) welcome.remove();
      const row = document.createElement('div');
      row.className = 'msg user';
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = text;
      row.appendChild(bubble);
      $('chat-messages').appendChild(row);
      $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
    }

    function appendAssistantPlaceholder() {
      const row = document.createElement('div');
      row.className = 'msg assistant';
      row.innerHTML = `<div class="avatar">AI</div><div class="bubble"><div class="typing"><span class="typing-dots"><span></span><span></span><span></span></span> Thinking on ${escapeHtml(state.currentModel || 'model')}...</div></div>`;
      $('chat-messages').appendChild(row);
      $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
      return row;
    }

    function populateAssistantRow(row, data, elapsedSec) {
      const bubble = row.querySelector('.bubble');
      bubble.innerHTML = '';

      const tools = Array.isArray(data.tools) ? data.tools : [];
      if (tools.length) {
        const details = document.createElement('details');
        details.className = 'tools-box';
        details.innerHTML = `<summary>&#9889; ${tools.length} tool step${tools.length > 1 ? 's' : ''} executed</summary>` +
          tools.map((t) => `<div class="tool-chip">${escapeHtml(t)}</div>`).join('');
        bubble.appendChild(details);
      }

      const bodyText = data.reply || data.output || data.error || '(No output)';
      bubble.appendChild(renderMarkdown(bodyText));

      const meta = document.createElement('div');
      meta.className = 'msg-meta';
      meta.textContent = `${state.currentModel || 'agent'} · ${elapsedSec.toFixed(1)}s`;
      bubble.appendChild(meta);
      $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
    }

    async function sendTask(rawText) {
      if (state.sending) return;
      const role = $('role-select').value;
      const displayText = role ? `@${role} ${rawText}` : rawText;
      const task = role
        ? `Delegate this task to the ${role} agent using delegate_task: ${rawText}`
        : rawText;

      state.sending = true;
      $('send-btn').disabled = true;
      appendUserMessage(displayText);
      const pendingRow = appendAssistantPlaceholder();
      const started = performance.now();
      try {
        const resp = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ task, session_id: state.sessionId, display_text: displayText })
        });
        const data = await resp.json();
        if (data.session_id) state.sessionId = data.session_id;
        populateAssistantRow(pendingRow, data, (performance.now() - started) / 1000);
      } catch (err) {
        populateAssistantRow(pendingRow, { error: String(err) }, (performance.now() - started) / 1000);
      } finally {
        state.sending = false;
        $('send-btn').disabled = false;
        refreshAll();
      }
    }

    // Chat form + auto-resize textarea
    const chatInput = $('chat-input');
    chatInput.addEventListener('input', () => {
      chatInput.style.height = 'auto';
      chatInput.style.height = Math.min(chatInput.scrollHeight, 180) + 'px';
    });
    chatInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' && !ev.shiftKey) {
        ev.preventDefault();
        $('chat-form').requestSubmit();
      }
    });
    $('chat-form').addEventListener('submit', (ev) => {
      ev.preventDefault();
      const val = chatInput.value.trim();
      if (!val) return;
      chatInput.value = '';
      chatInput.style.height = 'auto';
      sendTask(val);
    });

    document.querySelectorAll('.starter').forEach((btn) => {
      btn.addEventListener('click', () => {
        switchView('chat');
        sendTask(btn.dataset.prompt);
      });
    });

    $('new-chat-btn').addEventListener('click', async () => {
      await fetch('/api/chat/clear', { method: 'POST' });
      state.sessionId = null;
      $('chat-messages').innerHTML = `
        <div class="welcome" id="welcome-screen">
          <h2>New conversation started</h2>
          <p>Previous chats are saved in the left sidebar.</p>
        </div>
      `;
      switchView('chat');
      showToast('Started new chat');
      refreshSessions();
      refreshStatus();
    });

    $('refresh-btn').addEventListener('click', () => {
      refreshAll();
      showToast('Refreshed');
    });

    $('mem-form').addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const key = $('mem-key').value.trim();
      const content = $('mem-val').value.trim();
      const scope = $('mem-scope').value;
      if (!key || !content) return;
      await fetch('/api/memories', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key, content, scope })
      });
      $('mem-key').value = '';
      $('mem-val').value = '';
      showToast(`Saved memory "${key}"`);
      refreshMemories();
    });

    $('mem-search').addEventListener('input', () => refreshMemories());
    $('mem-scope-filters').querySelectorAll('.filter-pill').forEach((pill) => {
      pill.addEventListener('click', () => {
        $('mem-scope-filters').querySelectorAll('.filter-pill').forEach((p) => p.classList.remove('active'));
        pill.classList.add('active');
        state.memScope = pill.dataset.scope;
        refreshMemories();
      });
    });

    $('audit-risk-filters').querySelectorAll('.filter-pill').forEach((pill) => {
      pill.addEventListener('click', () => {
        $('audit-risk-filters').querySelectorAll('.filter-pill').forEach((p) => p.classList.remove('active'));
        pill.classList.add('active');
        state.auditRisk = pill.dataset.risk;
        renderAudits();
      });
    });

    refreshAll();
  </script>
</body>
</html>
"""


def _collect_system_metrics(workspace: Any) -> dict[str, Any]:
    usage = shutil.disk_usage(str(workspace))
    metrics: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "cpu_cores": os.cpu_count() or 0,
        "disk_free_gb": round(usage.free / (1024 ** 3), 1),
        "disk_total_gb": round(usage.total / (1024 ** 3), 1),
        "gpu": None,
    }
    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if gpu.returncode == 0 and gpu.stdout.strip():
            parts = [p.strip() for p in gpu.stdout.strip().splitlines()[0].split(",")]
            if len(parts) == 5:
                metrics["gpu"] = {
                    "name": parts[0],
                    "vram_used_mib": int(parts[1]),
                    "vram_total_mib": int(parts[2]),
                    "util_pct": int(parts[3]),
                    "temp_c": int(parts[4]),
                }
    except Exception:
        pass
    return metrics


def _parse_run_output(raw_output: str) -> tuple[list[str], str]:
    tools: list[str] = []
    reply_lines: list[str] = []
    for line in raw_output.splitlines():
        stripped = line.strip()
        if stripped.startswith(("[tool]", "[agent:")):
            tools.append(stripped)
        elif stripped.startswith("[") and ":tool]" in stripped:
            tools.append(stripped)
        elif stripped.startswith("agent>"):
            reply_lines.append(stripped[len("agent>"):].lstrip())
        else:
            reply_lines.append(line)
    reply = "\n".join(reply_lines).strip()
    return tools, reply


def create_dashboard_server(
    backend: LLMBackend,
    config: Config,
    host: str = "127.0.0.1",
    port: int = 8765,
    auto_approve: bool = False,
) -> ThreadingHTTPServer:
    memory_store = MemoryStore(config.workspace / "agent_memory.db")
    session_store = SessionStore(config.workspace / "agent_sessions.db")
    audit_logger = AuditLogger(config.workspace / "agent_audit.jsonl")
    messages: list[dict[str, Any]] = []
    chat_lock = threading.Lock()
    state: dict[str, Any] = {"backend": backend, "config": config, "session_id": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            cur_backend: LLMBackend = state["backend"]
            cur_config: Config = state["config"]

            if parsed.path == "/":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                ok, health_msg = cur_backend.health_check()
                self._send_json(
                    {
                        "provider": cur_config.provider,
                        "model": cur_config.model,
                        "context_window": cur_config.context_window,
                        "message_count": len(messages),
                        "workspace": str(cur_config.workspace),
                        "health_ok": ok,
                        "health_message": health_msg,
                        "system_info": get_system_info(cur_config.workspace),
                        "metrics": _collect_system_metrics(cur_config.workspace),
                        "agents": [
                            {
                                "role": p.role,
                                "description": p.description,
                                "tools": list(p.allowed_tools),
                            }
                            for p in SPECIALIZED_AGENTS.values()
                        ],
                    }
                )
                return

            if parsed.path == "/api/models":
                models = cur_backend.list_models()
                self._send_json(
                    {
                        "provider": cur_config.provider,
                        "current": cur_config.model,
                        "models": models,
                    }
                )
                return

            if parsed.path == "/api/memories":
                qs = urllib.parse.parse_qs(parsed.query)
                query = (qs.get("q") or [""])[0]
                scope = (qs.get("scope") or [""])[0] or None
                try:
                    entries = [asdict(e) for e in memory_store.search(query=query, scope=scope)]
                    self._send_json(entries)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/audit":
                self._send_json(audit_logger.recent(limit=60))
                return

            if parsed.path == "/api/sessions":
                self._send_json([asdict(s) for s in session_store.list_sessions(limit=50)])
                return

            if parsed.path.startswith("/api/sessions/"):
                sid = parsed.path[len("/api/sessions/"):].strip()
                loaded = session_store.get_session(sid)
                if loaded is None:
                    self._send_json({"error": "Session not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                with chat_lock:
                    state["session_id"] = sid
                    messages.clear()
                    messages.extend(
                        m for m in loaded["raw_messages"]
                        if isinstance(m, dict) and m.get("role") in {"user", "assistant", "tool"}
                    )
                self._send_json({
                    "id": loaded["id"],
                    "title": loaded["title"],
                    "model": loaded["model"],
                    "messages": loaded["messages"],
                })
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            cur_backend: LLMBackend = state["backend"]
            cur_config: Config = state["config"]

            if parsed.path == "/api/model":
                try:
                    data = self._read_json()
                    model = str(data.get("model", "")).strip()
                    if not model:
                        self._send_json({"error": "model is required"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    new_config = replace(cur_config, model=model)
                    new_backend = create_backend(new_config)
                    with chat_lock:
                        state["config"] = new_config
                        state["backend"] = new_backend
                    audit_logger.record("user", "switch_model", "ok", risk="low", details={"model": model})
                    self._send_json({"model": model, "provider": new_config.provider})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/memories":
                try:
                    data = self._read_json()
                    entry = memory_store.save(
                        key=str(data.get("key", "")),
                        content=str(data.get("content", "")),
                        scope=str(data.get("scope", "project")),
                    )
                    self._send_json(asdict(entry), status=HTTPStatus.CREATED)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/memories/delete":
                try:
                    data = self._read_json()
                    key = str(data.get("key", "")).strip()
                    scope = data.get("scope")
                    scope_val = str(scope).strip() if scope else None
                    deleted = memory_store.delete(key=key, scope=scope_val)
                    self._send_json({"deleted": deleted})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/chat/clear":
                with chat_lock:
                    messages.clear()
                    state["session_id"] = None
                self._send_json({"cleared": True})
                return

            if parsed.path == "/api/sessions/delete":
                try:
                    data = self._read_json()
                    sid = str(data.get("id", "")).strip()
                    deleted = session_store.delete_session(sid)
                    with chat_lock:
                        if state["session_id"] == sid:
                            state["session_id"] = None
                            messages.clear()
                    self._send_json({"deleted": deleted})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/chat":
                try:
                    data = self._read_json()
                    task = str(data.get("task", "")).strip()
                    display_text = str(data.get("display_text", task)).strip() or task
                    req_sid = data.get("session_id")
                    if not task:
                        self._send_json({"error": "task is required"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    buf = io.StringIO()
                    started = time.perf_counter()
                    with chat_lock:
                        active_sid = session_store.ensure_session(
                            str(req_sid).strip() if req_sid else state["session_id"],
                            first_prompt=display_text,
                            model=state["config"].model,
                        )
                        state["session_id"] = active_sid
                        session_store.append_display_message(
                            active_sid,
                            role="user",
                            display_text=display_text,
                            model=state["config"].model,
                            raw_message={"role": "user", "content": task},
                        )
                        run_task(
                            state["backend"],
                            state["config"],
                            messages,
                            task,
                            output=buf,
                            auto_approve=auto_approve,
                            memory_store=memory_store,
                            audit_logger=audit_logger,
                        )
                        elapsed_ms = int((time.perf_counter() - started) * 1000)
                        raw_out = buf.getvalue().strip()
                        tools, reply = _parse_run_output(raw_out)
                        session_store.append_display_message(
                            active_sid,
                            role="assistant",
                            display_text=reply or raw_out,
                            tools=tools,
                            elapsed_ms=elapsed_ms,
                            model=state["config"].model,
                            raw_message={"role": "assistant", "content": reply or raw_out},
                        )
                    self._send_json(
                        {
                            "session_id": active_sid,
                            "output": raw_out,
                            "reply": reply,
                            "tools": tools,
                            "elapsed_ms": elapsed_ms,
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)

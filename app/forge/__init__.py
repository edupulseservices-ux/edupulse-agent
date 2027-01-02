"""Forge Phase 1 — Verified, isolated software-building controller for Noodle.

Implements the local single-user profile from Technical Engineering Paper: Forge v0.1:
  - Canonical task state machine & append-only event log
  - Isolated per-task disposable workspaces with strict path containment
  - Evidence-based verification ladder (honestly separates pass/fail/skipped/not_run)
  - Canonical payload SHA-256 one-use expiring approvals
  - Strictly uses EduPulse's own local ModelClient (zero Ollama, zero external APIs)
"""
__version__ = "0.1.0"

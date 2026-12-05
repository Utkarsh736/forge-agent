# Forge — Product Specification

## 1. Overview

Forge is an open-source, modular, model-agnostic agent harness designed primarily for terminal-based software development workflows.

Its objective is to provide an extensible runtime that allows users to interact with LLMs, execute tools, manage conversations, and perform multi-step tasks within a controlled environment.

The project is being developed using Python, prioritizing simplicity, modularity, testability, and extensibility.

## 2. Product Goals

- Build an agent runtime from first principles.
- Support multiple LLM providers through a common internal interface.
- Allow users to interact with the agent through a terminal.
- Provide controlled access to filesystem and shell tools.
- Maintain persistent and resumable agent sessions.
- Implement context management for long-running interactions.
- Provide an extensible architecture for custom tools and skills.
- Remain usable with user-provided API credentials and local inference providers.
- Support self-hosting and open-source contributions.

## 3. Initial Target Audience

- Developers who want a terminal-based AI coding assistant.
- Developers who want to use their own model providers and API keys.
- AI engineers interested in agent runtime architecture.
- Contributors interested in extending the tool and provider ecosystem.

## 4. Initial MVP Scope

The initial release will focus on:

1. A working terminal interface.
2. Model provider integration.
3. A reliable agent execution loop.
4. Tool registration and execution.
5. Workspace-scoped filesystem access.
6. Controlled shell execution.
7. Persistent conversation sessions.
8. Basic context management.

## 5. Product Principles

- Python-first implementation.
- Provider-independent agent runtime.
- Minimal external dependencies.
- Explicit security boundaries around tool execution.
- Independently testable components.
- Configuration-driven provider selection.
- No mandatory paid infrastructure.
- Small, incremental development milestones.

## 6. Non-Goals for Initial Releases

The following are intentionally excluded from the initial scope:

- Training or fine-tuning foundation models.
- Building custom GPU inference infrastructure.
- Distributed multi-agent orchestration.
- A graphical web interface.
- A hosted multi-tenant SaaS service.
- A plugin marketplace.
- Complex autonomous planning frameworks.

These may be considered after the core runtime becomes reliable.

## 7. Long-Term Direction

Forge should eventually support custom tools, reusable skills, MCP integrations, multiple providers, advanced context management, evaluation workflows, and optional API-based deployment.

The architecture should allow these capabilities to be introduced without requiring a rewrite of the core agent runtime.

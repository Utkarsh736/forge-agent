# Forge — Initial Architecture

## 1. Architectural Approach

Forge will use a modular architecture with clear separation between:

- User interface
- Application logic
- Model communication
- Tool execution
- Configuration
- Persistence

The initial implementation will remain deliberately small. Components will be separated when there is a meaningful reason to do so.

## 2. High-Level Architecture

```text
User
 |
 v
CLI
 |
 v
Application / Agent Runtime
 |
 v
Model Provider
 |
 v
External LLM API
```

The model provider is initially responsible for communicating with the configured model API and returning its response.

Tool execution, session persistence, and context management will be added in subsequent milestones.

## 3. Planned Components

### CLI

Responsible for accepting user input and displaying application output.

### Core Runtime

Responsible for coordinating agent execution, managing application state, and eventually implementing the model/tool interaction loop.

### Provider Layer

Responsible for communicating with external or local model providers.

Provider implementations should eventually conform to a common internal interface.

### Tool Layer

Responsible for registering tools, validating tool arguments, dispatching tool calls, and returning execution results.

### Runtime and Security

Responsible for workspace boundaries, operation permissions, execution limits, and subprocess management.

### Persistence

Responsible for storing and restoring agent sessions and execution history.

### Configuration

Responsible for loading and validating user settings and provider configuration.

## 4. Architectural Principles

- Core agent logic must not depend on a particular model provider.
- External API formats should be normalized at the provider boundary.
- Tools should have explicit input and output contracts.
- Tool implementations should be independently testable.
- User configuration and credentials must remain separate from source code.
- Untrusted model output must be validated before execution.
- External operations should have explicit timeout and failure handling.

## 5. Initial Technology Choices

| Concern | Technology |
|---|---|
| Language | Python |
| Package management | uv |
| HTTP client | urllib initially; HTTPX for the provider implementation |
| Data validation | Pydantic |
| CLI | Python initially; Typer later |
| Testing | pytest |
| Linting | Ruff |
| Persistence | JSONL initially |
| API server | FastAPI later |

## 6. Future Architecture Extensions

Potential future extensions include:

- Streaming responses
- Multiple provider adapters
- Tool registries and permissions
- Persistent sessions
- Context management and compaction
- MCP client integration
- Reusable skills
- API server
- Observability and evaluation
- Container-based execution isolation

These are future directions and are not dependencies of the initial implementation.

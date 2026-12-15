# Decisions

Why this project is built the way it is, oldest first. One entry per decision that changes a
contract, a dependency, a data format or the architecture; IDs are consecutive and never reused.

<!-- Entry format:
### ADR-NNN: <decision in one line>
- **Date**: YYYY-MM-DD
- **Status**: Accepted
- **Context**: <what forced the decision>
- **Decision**: <what was decided>
- **Consequences**: <what follows, including what it costs>
-->

### ADR-001: Python 3 stdlib-only CLI with offline GGUF header parsing for VRAM fit
- **Date**: 2026-12-15
- **Status**: Accepted
- **Context**: Users need a zero-friction click-and-run launcher for llama-server across Windows, macOS, and Linux with accurate VRAM/RAM fit checking without pip installs or external web API dependencies
- **Decision**: Implement gguf-run in Python 3 stdlib only, parse GGUF v2/v3 headers directly for exact KV-cache and weight VRAM sizing (with heuristic fallback), persist user config atomically in ~/.config/gguf-run/config.json, and ship double-click start.bat / start.sh / start.command wrappers
- **Consequences**: Zero runtime dependencies beyond Python 3.9+, instant offline fit estimation (<2ms/file), trivial unittest coverage, and clean optional sync for OpenCode/T3 Code

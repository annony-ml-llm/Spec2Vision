# Spec2Vision Agent Runtime

Executes deterministic multi-agent loops with explicit role boundaries and persisted per-role artifacts.

## Runtime Roles

- `architect`
- `generator`
- `data_validator`
- `tester`
- `critic`
- `verification_meta`

## Current Behavior

- All LLM-backed role execution goes through `spec2vision_agent_runtime.llm.LLMClient`.
- The coordinator builds layered role context, renders prompt manifests, records traces, and enforces bounded retries and halt conditions.
- The runtime persists canonical context snapshots, per-role traces, generated artifacts, and handoff metadata into each run bundle.
- Primary benchmark runs can selectively disable specific mechanisms or roles through experiment-level switches without changing the core execution spine.

## Notes

- This runtime is exercised through the API service and the scripts in `tooling/scripts/spec2vision/`, especially `run_phase2_smoke.py` and `run_paper_experiment.py`.
- Verification and evaluation signals remain advisory in the current Phase 2 setup; they are persisted for analysis rather than used as hard completion gates.

# Spec2Vision Architecture

## Mission

Build deterministic, production-ready computer vision systems from formal specifications using coordinated AI agents.

## Design Pillars

1. Specification first: CV-Spec contracts define scope, constraints, and acceptance criteria.
2. Multi-agent separation of concerns: architect, generator, data validator, tester, critic, and verification meta-agent.
3. Verification before trust: logic checks run before benchmark scoring.
4. Reproducible research: every run is benchmarked and failure-labeled.

## Runtime Topology

- `apps/spec2vision-api/` receives specs and starts runs.
- `apps/spec2vision-agent-runtime/` executes role loops and hands off outputs.
- `tooling/scripts/spec2vision/run_paper_experiment.py` executes the paper benchmark grid and stages run bundles.
- `tooling/scripts/spec2vision/generate_phase2_paper_report.py` derives reviewer-facing report artifacts from those bundles.

## Knowledge and Contracts

- `packages/python/spec2vision-cv-spec/` defines the formal language and validators.
- `packages/python/spec2vision-ctx/` builds layered context windows for deterministic prompting.
- `packages/python/spec2vision-verifier/` provides static and semantic compliance checks.
- `packages/python/spec2vision-bench/` defines benchmark tasks, metrics, and scoring.

## Research Alignment

The architecture directly supports the dissertation thesis:

- formalization of domain knowledge via CV-Spec,
- reliable multi-agent CV engineering,
- logical compliance meta-verification,
- empirical evaluation on CV-Bench with failure taxonomy.

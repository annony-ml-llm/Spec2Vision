from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_module():
    module_path = (
        Path(__file__).resolve().parents[1] / "generate_phase2_paper_tables.py"
    )
    spec = importlib.util.spec_from_file_location(
        "generate_phase2_paper_tables_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def test_generate_phase2_paper_tables_writes_condition_rows(tmp_path: Path) -> None:
    module = _load_module()
    report_path = tmp_path / "phase2_paper_experiment_report.json"
    _write_json(
        report_path,
        {
            "conditions": {
                "spec2vision": {
                    "transport_completed_rate": {"true": 20, "known": 20},
                    "artifact_complete_rate": {"true": 20, "known": 20},
                    "core_runnable_rate": {"true": 20, "known": 20},
                    "generated_tests_passed_rate": {"true": 20, "known": 20},
                    "full_test_success_rate": {"true": 20, "known": 20},
                    "advisory_warning_rate": {"true": 4, "known": 20},
                    "diagnostic_quality": {
                        "remediation_rate": {"true": 20, "known": 20, "rate_pct": 100.0}
                    },
                },
                "spec2vision_no_compatibility_scaffold": {
                    "transport_completed_rate": {"true": 19, "known": 20},
                    "artifact_complete_rate": {"true": 20, "known": 20},
                    "core_runnable_rate": {"true": 18, "known": 20},
                    "generated_tests_passed_rate": {"true": 17, "known": 20},
                    "full_test_success_rate": {"true": 17, "known": 20},
                    "advisory_warning_rate": {"true": 4, "known": 20},
                    "diagnostic_quality": {
                        "remediation_rate": {"true": 19, "known": 20, "rate_pct": 95.0}
                    },
                },
                "spec2vision_no_generator_static_preflight": {
                    "transport_completed_rate": {"true": 18, "known": 20},
                    "artifact_complete_rate": {"true": 19, "known": 20},
                    "core_runnable_rate": {"true": 17, "known": 20},
                    "generated_tests_passed_rate": {"true": 16, "known": 20},
                    "full_test_success_rate": {"true": 16, "known": 20},
                    "advisory_warning_rate": {"true": 4, "known": 20},
                    "diagnostic_quality": {
                        "remediation_rate": {"true": 18, "known": 20, "rate_pct": 90.0}
                    },
                },
                "spec2vision_no_architect_contract_guidance": {
                    "transport_completed_rate": {"true": 17, "known": 20},
                    "artifact_complete_rate": {"true": 19, "known": 20},
                    "core_runnable_rate": {"true": 15, "known": 20},
                    "generated_tests_passed_rate": {"true": 14, "known": 20},
                    "full_test_success_rate": {"true": 14, "known": 20},
                    "advisory_warning_rate": {"true": 4, "known": 20},
                    "diagnostic_quality": {
                        "remediation_rate": {"true": 17, "known": 20, "rate_pct": 85.0}
                    },
                },
                "spec2vision_no_structural_repair": {
                    "transport_completed_rate": {"true": 18, "known": 20},
                    "artifact_complete_rate": {"true": 20, "known": 20},
                    "core_runnable_rate": {"true": 16, "known": 20},
                    "generated_tests_passed_rate": {"true": 15, "known": 20},
                    "full_test_success_rate": {"true": 15, "known": 20},
                    "advisory_warning_rate": {"true": 4, "known": 20},
                    "diagnostic_quality": {
                        "remediation_rate": {"true": 18, "known": 20, "rate_pct": 90.0}
                    },
                },
                "single_agent_fullspec": {
                    "run_count": 20,
                    "transport_completed_rate": {"true": 16, "known": 20},
                    "artifact_complete_rate": {"true": 18, "known": 20},
                    "core_runnable_rate": {"true": 16, "known": 20},
                    "generated_tests_passed_rate": {"true": 16, "known": 20},
                    "full_test_success_rate": {"true": 16, "known": 20},
                    "advisory_warning_rate": {"true": 2, "known": 20},
                },
                "single_agent_source_spec": {
                    "run_count": 20,
                    "transport_completed_rate": {"true": 13, "known": 20},
                    "artifact_complete_rate": {"true": 20, "known": 20},
                    "core_runnable_rate": {"true": 14, "known": 20},
                    "generated_tests_passed_rate": {"true": 13, "known": 20},
                    "full_test_success_rate": {"true": 13, "known": 20},
                    "advisory_warning_rate": {"true": 4, "known": 20},
                },
                "coding_agent_spec_aware": {
                    "run_count": 20,
                    "transport_completed_rate": {"true": 12, "known": 20},
                    "artifact_complete_rate": {"true": 20, "known": 20},
                    "core_runnable_rate": {"true": 15, "known": 20},
                    "generated_tests_passed_rate": {"true": 12, "known": 20},
                    "full_test_success_rate": {"true": 12, "known": 20},
                    "advisory_warning_rate": {"true": 3, "known": 20},
                },
                "coding_agent": {
                    "run_count": 20,
                    "transport_completed_rate": {"true": 7, "known": 20},
                    "artifact_complete_rate": {"true": 20, "known": 20},
                    "core_runnable_rate": {"true": 9, "known": 20},
                    "generated_tests_passed_rate": {"true": 7, "known": 20},
                    "full_test_success_rate": {"true": 7, "known": 20},
                    "advisory_warning_rate": {"true": 5, "known": 20},
                },
                "naive_prompt": {
                    "run_count": 20,
                    "transport_completed_rate": {"true": 20, "known": 20},
                    "artifact_complete_rate": {"true": 0, "known": 20},
                    "core_runnable_rate": {"true": 0, "known": 0},
                    "generated_tests_passed_rate": {"true": 0, "known": 0},
                    "full_test_success_rate": {"true": 0, "known": 0},
                    "advisory_warning_rate": {"true": 10, "known": 20},
                },
            },
            "ablation_summary": {
                "base_condition_label": "spec2vision",
                "comparators": [
                    {
                        "condition_label": "spec2vision_no_structural_repair",
                        "comparison_rows": [
                            {
                                "metric": "transport_completed_rate",
                                "base_value": "20/20 (100.0%)",
                                "variant_value": "18/20 (90.0%)",
                            },
                            {
                                "metric": "full_test_success_rate",
                                "base_value": "20/20 (100.0%)",
                                "variant_value": "15/20 (75.0%)",
                            },
                            {
                                "metric": "diagnostic_quality.remediation_rate",
                                "base_value": "20/20 (100.0%)",
                                "variant_value": "18/20 (90.0%)",
                            },
                        ],
                    }
                ],
            },
            "budget_summary": {
                "by_condition": [
                    {
                        "mode": "spec2vision",
                        "total_duration_ms": 1200.0,
                        "total_llm_call_count": 10,
                        "total_tokens": 5000,
                        "tokens_per_completed_run": 250.0,
                    }
                ]
            },
        },
    )

    out_dir = tmp_path / "generated"
    outputs = module.generate_tables(report_json_path=report_path, output_dir=out_dir)
    outcomes = Path(outputs["outcomes_rows_tex"]).read_text(encoding="utf-8")
    ablation = Path(outputs["ablation_rows_tex"]).read_text(encoding="utf-8")

    assert "\\texttt{spec2vision}" in outcomes
    assert "\\texttt{spec2vision\\_no\\_compatibility\\_scaffold}" in outcomes
    assert "\\texttt{spec2vision\\_no\\_generator\\_static\\_preflight}" in outcomes
    assert "\\texttt{spec2vision\\_no\\_architect\\_contract\\_guidance}" in outcomes
    assert "\\texttt{spec2vision\\_no\\_structural\\_repair}" in outcomes
    assert "\\texttt{single\\_agent\\_source\\_spec}" in outcomes
    assert "\\texttt{coding\\_agent\\_spec\\_aware}" in outcomes
    assert "\\texttt{coding\\_agent}" in outcomes
    assert "\\texttt{naive\\_prompt}" in outcomes
    assert "\\texttt{naive\\_prompt} & 20/20 & 0/20 & -- & -- & -- & 10/20" in outcomes
    assert outcomes.index(
        "\\texttt{spec2vision\\_no\\_compatibility\\_scaffold}"
    ) < outcomes.index("\\texttt{spec2vision\\_no\\_generator\\_static\\_preflight}")
    assert outcomes.index(
        "\\texttt{spec2vision\\_no\\_generator\\_static\\_preflight}"
    ) < outcomes.index("\\texttt{spec2vision\\_no\\_architect\\_contract\\_guidance}")
    assert outcomes.index(
        "\\texttt{spec2vision\\_no\\_architect\\_contract\\_guidance}"
    ) < outcomes.index("\\texttt{spec2vision\\_no\\_structural\\_repair}")
    assert outcomes.index("\\texttt{coding\\_agent}") < outcomes.index(
        "\\texttt{coding\\_agent\\_spec\\_aware}"
    )
    assert outcomes.index("\\texttt{coding\\_agent\\_spec\\_aware}") < outcomes.index(
        "\\texttt{single\\_agent\\_source\\_spec}"
    )
    assert outcomes.index("\\texttt{single\\_agent\\_source\\_spec}") < outcomes.index(
        "\\texttt{single\\_agent\\_fullspec}"
    )
    assert outcomes.index("\\texttt{single\\_agent\\_fullspec}") < outcomes.index(
        "\\texttt{naive\\_prompt}"
    )
    assert (
        "\\texttt{spec2vision\\_no\\_structural\\_repair}: diagnostic_quality.remediation_rate & 20/20 (100.0%) & 18/20 (90.0%)"
        in ablation
    )
    signals = Path(outputs["signals_rows_tex"]).read_text(encoding="utf-8")
    alignment = Path(outputs["alignment_rows_tex"]).read_text(encoding="utf-8")
    budget = Path(outputs["budget_rows_tex"]).read_text(encoding="utf-8")
    assert "0/20; none" in signals
    assert "\\texttt{spec2vision} & -- & --" in alignment
    assert "\\texttt{spec2vision} & 1,200 & 10 & 5,000 & 250.00" in budget


def test_generate_phase2_paper_tables_handles_missing_conditions(
    tmp_path: Path,
) -> None:
    module = _load_module()
    report_path = tmp_path / "phase2_paper_experiment_report.json"
    _write_json(report_path, {"conditions": {}})

    out_dir = tmp_path / "generated"
    outputs = module.generate_tables(report_json_path=report_path, output_dir=out_dir)
    assert Path(outputs["outcomes_rows_tex"]).read_text(encoding="utf-8") == ""
    assert Path(outputs["ablation_rows_tex"]).read_text(encoding="utf-8") == ""
    assert Path(outputs["signals_rows_tex"]).read_text(encoding="utf-8") == ""
    assert Path(outputs["alignment_rows_tex"]).read_text(encoding="utf-8") == ""
    assert Path(outputs["budget_rows_tex"]).read_text(encoding="utf-8") == ""

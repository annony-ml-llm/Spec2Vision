from enum import StrEnum


# AI-ANCHOR: core: canonical run states
class RunStatus(StrEnum):
    DRAFT = "draft"
    VALIDATING = "validating"
    PLANNING = "planning"
    RUNNING = "running"
    VERIFYING = "verifying"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


# AI-ANCHOR: core: canonical role taxonomy used across runtime contracts
class AgentRole(StrEnum):
    ARCHITECT = "architect"
    GENERATOR = "generator"
    DATA_VALIDATOR = "data_validator"
    TESTER = "tester"
    CRITIC = "critic"
    VERIFICATION_META = "verification_meta"


# AI-ANCHOR: core: canonical role-step terminal states for run replay
class RoleStepStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    HALTED = "halted"
    SKIPPED = "skipped"


# AI-ANCHOR: core: canonical artifact materialization taxonomy
class ArtifactKind(StrEnum):
    FILE = "file"
    JSON = "json"
    REPORT = "report"
    LOG = "log"
    # Compatibility: historically used as origin ("runtime generated artifact").
    GENERATED = "generated"


# AI-ANCHOR: core: canonical finding severity taxonomy
class FindingSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


# AI-ANCHOR: core: report base taxonomy for extensible report bundles
class ReportType(StrEnum):
    VERIFICATION = "verification"
    EVALUATION = "evaluation"
    RUNTIME = "runtime"


# AI-ANCHOR: core: run halt reason taxonomy for deterministic lifecycle exits
class HaltReason(StrEnum):
    CONTRACT_VIOLATION = "contract_violation"
    VALIDATION_FAILED = "validation_failed"
    VERIFICATION_FAILED = "verification_failed"
    RUNTIME_ERROR = "runtime_error"
    MANUAL_STOP = "manual_stop"

from dataclasses import dataclass


# AI-ANCHOR: verifier: finding model
@dataclass(slots=True)
class VerificationFinding:
    severity: str
    code: str
    path: str
    message: str
    suggested_fix: str | None = None
    source: str = "verification"

    def as_dict(self) -> dict[str, str | None]:
        return {
            "severity": self.severity,
            "code": self.code,
            "path": self.path,
            "message": self.message,
            "hint": self.suggested_fix,
            "source": self.source,
        }

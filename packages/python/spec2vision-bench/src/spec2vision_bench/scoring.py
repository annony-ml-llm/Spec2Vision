from spec2vision_bench.metrics import ScoreCard


# AI-ANCHOR: bench: scalar scoring helper
def weighted_score(card: ScoreCard) -> float:
    return (
        card.task_success * 0.4
        + card.spec_compliance * 0.3
        + card.maintainability * 0.2
        + card.time_to_solution * 0.1
    )

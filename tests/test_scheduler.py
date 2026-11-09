from ibn.scheduler import ClarifyDecision, InvalidDecision, RejectDecision


def test_decision_types_preserve_reasons():
    assert ClarifyDecision("need details").reason == "need details"
    assert RejectDecision("unsafe").reason == "unsafe"
    assert InvalidDecision("bad JSON").reason == "bad JSON"

from src.train import DROP, PROTECTED, load, main


def test_protected_and_useless_columns_are_not_features():
    X, y, _ = load()
    assert not set(X.columns) & set(DROP + PROTECTED + ["Attrition"])
    assert len(X) == len(y) == 1470


def test_model_beats_baseline():
    m = main()
    assert m["test_auc"] > 0.7
    assert m["top20_attrition_rate"] > 1.5 * m["base_attrition_rate"]

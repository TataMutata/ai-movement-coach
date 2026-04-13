"""Session comparison logic (in-memory dicts)."""

from app.services.session_compare import _extract_scalar_metrics


def test_extract_scalar_metrics_flattens():
    blob = {
        "general": {
            "a": {"value": 1.0, "unit": "x"},
            "b": {"value": 2.0, "unit": "x"},
        },
        "specific": {"c": {"value": 3.0, "unit": "x"}},
    }
    out = _extract_scalar_metrics(blob)
    assert out["a"] == 1.0
    assert out["c"] == 3.0

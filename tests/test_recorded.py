"""Os arquivos gravados da tela web acompanham os relatórios e a API."""

import json

import pytest

pytest.importorskip("fastapi")

from creative_predictor import config
from creative_predictor.api import main, recorded


def test_results_match_the_reports():
    assert recorded.RESULTS_PATH.read_text() == recorded.build_results()


def test_recorded_predictions_match_the_report():
    assert recorded.OUTPUT_PATH.read_text() == recorded.build()
    channels = json.loads(recorded.build())["channels"]
    shorts = [s for c in channels for s in c["shorts"]]
    inside = sum(s["low"] <= s["real"] <= s["high"] for s in shorts)
    pairs = [sum(c[k] for c in channels) for k in ("pairs_right", "pairs_total")]
    # O resumo no topo de `reports/demo.md`.
    assert (pairs, inside, len(shorts)) == ([77, 114], 27, 61)


def test_openapi_contract_is_the_one_the_frontend_was_built_with():
    saved = config.ROOT_DIR / "frontend" / "openapi.json"
    assert json.loads(saved.read_text()) == main.app.openapi()

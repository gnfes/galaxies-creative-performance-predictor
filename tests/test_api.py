import json

import pandas as pd
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from creative_predictor import config, demo
from creative_predictor.api import main
from creative_predictor.api.uploads import save_upload
from creative_predictor.predict import service
from creative_predictor.predict.schemas import Prediction, Ranking

REQUEST = {
    "caption": "Look do dia",
    "planned_datetime": "2026-12-30T18:00:00",
    "sector": "moda",
    "channel": {"channel_id": "UC1"},
    "duration_s": 30,
    "use_vlm": True,
    "with_llm": False,
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    return TestClient(main.app)


@pytest.fixture
def received(monkeypatch):
    """Troca o modelo por uma previsão fixa e guarda a entrada recebida."""
    inputs = []

    def fake(inp):
        inputs.append(inp)
        return Prediction(
            creative_id=inp.creative_id,
            predicted_metric=120,
            interval_low=60,
            interval_high=300,
            relative_to_channel=1.2,
            band="na_media",
            channel_median_likes=100,
            confidence_flag=False,
        )

    monkeypatch.setattr(service, "predict_creative", fake)
    return inputs


def post(client, request=REQUEST, **kwargs):
    return client.post(
        "/api/predictions", data={"payload": json.dumps(request)}, **kwargs
    )


def test_opens_without_the_local_dataset(client):
    assert client.get("/api/status").json() == {"has_base": False, "history_end": None}
    assert client.get("/api/channels").json() == []


def test_channels_are_sorted_and_a_missing_country_is_null(client, tmp_path):
    row = {"sector": "moda", "region": "br", "kind": "marca", "holdout": False}
    pd.DataFrame(
        [
            row | {"channel_id": "2", "name": "Zara", "country": "BR"},
            row | {"channel_id": "1", "name": "amaro", "country": None},
        ]
    ).to_parquet(tmp_path / "channels.parquet")
    body = client.get("/api/channels").json()
    assert [(c["name"], c["country"]) for c in body] == [
        ("amaro", None),
        ("Zara", "BR"),
    ]


def test_prediction_without_video_uses_the_duration(client, received):
    response = post(client)
    assert response.status_code == 200
    assert response.json()["predicted_metric"] == 120
    assert received[0].duration_s == 30
    # Sem vídeo não há o que mandar ao extrator.
    assert received[0].use_vlm is False


def test_prediction_stores_the_uploaded_video(client, received, monkeypatch):
    monkeypatch.setattr(main, "save_upload", lambda data, name: f"/{name}:{len(data)}")
    response = post(client, files={"video": ("a.mp4", b"1234", "video/mp4")})
    assert response.status_code == 200
    assert str(received[0].creative) == "/a.mp4:4"
    assert received[0].duration_s is None


def test_uploads_are_named_by_content(tmp_path):
    first = save_upload(b"video", "Campanha.MOV", tmp_path)
    again = save_upload(b"video", "outro.mov", tmp_path)
    other = save_upload(b"outro video", "x.mp4", tmp_path)
    assert first == again and first.suffix == ".mov" and first.read_bytes() == b"video"
    assert other != first


def test_a_path_sent_by_the_client_is_ignored(client, received):
    assert post(client, REQUEST | {"creative": "/etc/passwd"}).status_code == 200
    assert received[0].creative is None


def test_invalid_input_and_failures_become_readable_errors(client, monkeypatch):
    assert post(client, REQUEST | {"caption": ""}).status_code == 422
    files = {"video": ("a.txt", b"1", "text/plain")}
    assert post(client, files=files).status_code == 415

    def broken(inp):
        raise RuntimeError("modelo ausente")

    monkeypatch.setattr(service, "predict_creative", broken)
    response = post(client)
    assert response.status_code == 500
    assert "modelo ausente" in response.json()["detail"]


def test_ranking_matches_each_video_to_its_creative(client, monkeypatch):
    received = []

    def fake(inputs):
        received.extend(inputs)
        return Ranking(predictions=[])

    monkeypatch.setattr(service, "rank_creatives", fake)
    monkeypatch.setattr(main, "save_upload", lambda data, name: f"/{name}")
    creative = {"caption": "a", "planned_datetime": "2026-12-30T18:00:00"}
    request = {
        "creatives": [creative | {"duration_s": 20}, creative | {"video": 0}],
        "sector": "moda",
        "channel": {"channel_id": "UC1"},
        "with_llm": False,
    }
    data = {"payload": json.dumps(request)}
    files = [("videos", ("b.mp4", b"1", "video/mp4"))]
    # O segundo criativo aponta para um vídeo que não veio.
    assert client.post("/api/rankings", data=data).status_code == 422
    assert client.post("/api/rankings", data=data, files=files).status_code == 200
    assert [(i.creative_id, i.duration_s) for i in received] == [
        ("criativo 1", 20),
        ("criativo 2", None),
    ]
    assert [i.creative and str(i.creative) for i in received] == [None, "/b.mp4"]


def test_ranking_needs_two_to_four_creatives(client):
    creative = {"caption": "a", "planned_datetime": "2026-12-30T18:00:00"}
    request = {"sector": "moda", "channel": {"channel_id": "UC1"}}
    for count in (1, 5):
        payload = json.dumps(request | {"creatives": [creative] * count})
        response = client.post("/api/rankings", data={"payload": payload})
        assert response.status_code == 422


def test_a_blank_caption_is_refused_in_portuguese(client, received):
    response = post(client, REQUEST | {"caption": "  "})
    assert response.status_code == 422
    assert response.json()["detail"][0]["msg"] == "Escreva a legenda do Short."
    assert received == []


@pytest.fixture
def unseen_channel(tmp_path):
    """Base com um canal fora do treino (UC1) e outro do treino (UC2)."""
    info = {"sector": "moda", "region": "br", "kind": "marca", "country": None}
    pd.DataFrame(
        [
            info | {"channel_id": "UC1", "name": "Canal A", "holdout": True},
            info | {"channel_id": "UC2", "name": "Canal B", "holdout": False},
        ]
    ).to_parquet(tmp_path / "channels.parquet")
    pd.DataFrame(
        [
            {
                "video_id": f"{channel_id}-{day}",
                "channel_id": channel_id,
                "holdout": channel_id == "UC1",
                "in_window": True,
                "likes": 100.0 * day,
                "published_at": pd.Timestamp(2026, 8, day, tz="UTC"),
                "title": f"Short do dia {day}",
                "description": "",
                "tags": [],
                "category_id": "26",
                "duration_s": 30.0,
                "sector": "moda",
                "region": "br",
                "kind": "marca",
            }
            for channel_id in ("UC1", "UC2")
            for day in (1, 2, 3)
        ]
    ).to_parquet(tmp_path / "shorts.parquet")


def test_backtest_compares_the_latest_shorts_with_the_real_likes(
    client, received, unseen_channel, monkeypatch, tmp_path
):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"1")
    monkeypatch.setattr(demo, "media_dir", lambda video_id: tmp_path)
    # O modelo põe o mais antigo na frente: erra o único par.
    monkeypatch.setattr(
        service,
        "rank_creatives",
        lambda inputs: Ranking(
            predictions=[service.predict_creative(inp) for inp in inputs]
        ),
    )
    request = {"channel_id": "UC1", "count": 2}
    body = client.post("/api/backtests", json=request).json()
    assert [(s["title"], s["likes"]) for s in body["shorts"]] == [
        ("Short do dia 2", 200),
        ("Short do dia 3", 300),
    ]
    assert (body["pairs_right"], body["pairs_total"]) == (0, 1)
    # O vídeo entra, mas nada vai ao Google sem ser pedido.
    assert [(i.creative, i.use_vlm) for i in received] == [(video, False)] * 2

    client.post("/api/backtests", json=request | {"use_vlm": True})
    assert received[-1].use_vlm is True
    client.post("/api/backtests", json=request | {"use_video": False, "use_vlm": True})
    assert (received[-1].creative, received[-1].use_vlm) == (None, False)


def test_backtest_only_takes_channels_left_out_of_training(client, unseen_channel):
    response = client.post("/api/backtests", json={"channel_id": "UC2"})
    assert response.status_code == 404
    assert "fora do treino" in response.json()["detail"]


def test_backtest_without_the_local_dataset_says_so(client):
    response = client.post("/api/backtests", json={"channel_id": "UC1"})
    assert response.status_code == 404
    assert "base coletada" in response.json()["detail"]

"""API HTTP usada pela tela web.

Uma camada fina sobre a mesma função Python e o mesmo agente que o servidor
MCP expõe. Os imports pesados (modelo, agente) ficam dentro das rotas, para a
API subir rápido e para o contrato OpenAPI poder ser gerado sem o modelo.
"""

import logging
from collections.abc import Callable
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import Json
from starlette.exceptions import HTTPException as StarletteHTTPException

from creative_predictor import config
from creative_predictor.api.schemas import (
    Backtest,
    BacktestRequest,
    Channel,
    PredictionRequest,
    PublishedShort,
    RankingRequest,
    Status,
)
from creative_predictor.app.helpers import save_upload
from creative_predictor.predict.schemas import CreativeInput, Prediction, Ranking

logger = logging.getLogger(__name__)

FRONTEND_DIST = config.ROOT_DIR / "frontend" / "dist"
VIDEO_SUFFIXES = (".mp4", ".mov", ".webm")
MAX_VIDEO_BYTES = 200 * 1024 * 1024

app = FastAPI(title="Creative Performance Predictor", version="1")


@app.get("/api/status")
def status() -> Status:
    path = config.PROCESSED_DIR / "shorts.parquet"
    if not path.is_file():
        return Status(has_base=False)
    shorts = pd.read_parquet(path, columns=["published_at", "in_window"])
    end = shorts.loc[shorts["in_window"], "published_at"].max()
    return Status(has_base=True, history_end=None if pd.isna(end) else end)


@app.get("/api/channels")
def channels() -> list[Channel]:
    """Canais da base, em ordem alfabética (vazio sem a base)."""
    path = config.PROCESSED_DIR / "channels.parquet"
    if not path.is_file():
        return []
    table = pd.read_parquet(path, columns=list(Channel.model_fields))
    table = table.sort_values("name", key=lambda names: names.str.casefold())
    return [
        Channel(
            **row | {"country": None if pd.isna(row["country"]) else row["country"]}
        )
        for row in table.to_dict("records")
    ]


@app.post("/api/predictions")
def predict(
    request: Annotated[Json[PredictionRequest], Form(alias="payload")],
    video: Annotated[UploadFile | None, File()] = None,
) -> Prediction:
    inp = request.to_input(_stored(video) if video else None)
    if request.with_llm:
        return _run(lambda: _agent([inp]).predictions[0])
    from creative_predictor.predict import service

    return _run(lambda: service.predict_creative(inp))


@app.post("/api/rankings")
def rank(
    request: Annotated[Json[RankingRequest], Form(alias="payload")],
    videos: Annotated[list[UploadFile] | None, File()] = None,
) -> Ranking:
    """Ordena criativos do mesmo canal pelo desempenho previsto."""
    videos = videos or []
    if any(c.video is not None and c.video >= len(videos) for c in request.creatives):
        raise HTTPException(422, "Um dos vídeos não foi enviado.")
    inputs = request.to_inputs([_stored(video) for video in videos])
    if request.with_llm:
        return _run(lambda: _agent(inputs))
    from creative_predictor.predict import service

    return _run(lambda: service.rank_creatives(inputs))


@app.post("/api/backtests")
def backtest(request: BacktestRequest) -> Backtest:
    """Prevê os últimos Shorts de um canal fora do treino como se fossem
    inéditos e devolve também as curtidas que eles tiveram."""
    from creative_predictor import demo

    if not (config.PROCESSED_DIR / "shorts.parquet").is_file():
        raise HTTPException(404, "Esta máquina não tem a base coletada.")
    groups = [group for _, group in demo.demo_groups(request.count)]
    group = next(
        (g for g in groups if g["channel_id"].iloc[0] == request.channel_id), None
    )
    if group is None:
        raise HTTPException(404, "Este canal não está entre os de fora do treino.")
    channels = pd.read_parquet(config.PROCESSED_DIR / "channels.parquet")
    inputs = demo.to_inputs(group, channels, request.use_video, request.use_vlm)
    from creative_predictor.predict import service

    ranking = _run(lambda: service.rank_creatives(inputs))
    likes = {
        inp.creative_id: int(value)
        for inp, value in zip(inputs, group["likes"], strict=True)
    }
    titles = {inp.creative_id: inp.caption for inp in inputs}
    right, total = demo.pairwise_hits(ranking, likes)
    return Backtest(
        shorts=[
            PublishedShort(
                title=titles[p.creative_id], likes=likes[p.creative_id], prediction=p
            )
            for p in ranking.predictions
        ],
        pairs_right=right,
        pairs_total=total,
    )


def _agent(inputs: list[CreativeInput]) -> Ranking:
    from creative_predictor.agent.graph import analyze

    return analyze(inputs)


def _run[T](task: Callable[[], T]) -> T:
    """Roda a previsão e devolve uma falha como mensagem para a tela."""
    try:
        return task()
    except Exception as error:
        logger.exception("Falha na previsão")
        raise HTTPException(500, f"Não foi possível prever: {error}") from error


def _stored(video: UploadFile) -> str:
    name = video.filename or ""
    if not name.lower().endswith(VIDEO_SUFFIXES):
        raise HTTPException(415, "Envie um vídeo em MP4, MOV ou WebM.")
    if (video.size or 0) > MAX_VIDEO_BYTES:
        raise HTTPException(413, "O vídeo passa de 200 MB.")
    return str(save_upload(video.file.read(), name))


class Frontend(StaticFiles):
    """A tela compilada. Endereços de página, como `/exemplos/...`, só existem
    no navegador: para eles vale o `index.html`."""

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as error:
            if error.status_code != 404 or path.startswith(("api/", "assets/")):
                raise
            return await super().get_response("index.html", scope)


if FRONTEND_DIST.is_dir():
    app.mount("/", Frontend(directory=FRONTEND_DIST, html=True))

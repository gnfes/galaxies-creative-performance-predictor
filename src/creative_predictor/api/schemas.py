"""Contratos da API que não existem em `predict.schemas`."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field
from pydantic_core import PydanticCustomError

from creative_predictor.predict.schemas import (
    ChannelInfo,
    CreativeInput,
    Prediction,
    Sector,
)


def _written(caption: str) -> str:
    caption = caption.strip()
    if not caption:
        raise PydanticCustomError("caption_missing", "Escreva a legenda do Short.")
    return caption


Caption = Annotated[str, AfterValidator(_written)]


class Status(BaseModel):
    """O que esta máquina tem para prever."""

    has_base: bool = Field(..., description="A base coletada está em data/processed")
    history_end: datetime | None = Field(
        None, description="Short mais recente da base; depois disso não há histórico"
    )


class Channel(BaseModel):
    """Canal da base, para a escolha na tela."""

    channel_id: str
    name: str
    sector: Sector
    region: Literal["br", "global"]
    kind: Literal["marca", "criador"]
    country: str | None
    holdout: bool = Field(..., description="Fora do treino")


class PredictionRequest(BaseModel):
    """Criativo descrito na tela. O vídeo vai à parte, como arquivo: a API não
    aceita caminhos nem URLs, que leriam arquivos desta máquina."""

    caption: Caption
    planned_datetime: datetime = Field(
        ..., description="Sem fuso, vale o horário local do canal"
    )
    sector: Sector
    channel: ChannelInfo
    duration_s: float | None = Field(None, gt=0, le=180)
    use_vlm: bool = False
    with_llm: bool = Field(True, description="Explicação pelo LLM local (Ollama)")

    def to_input(self, video: str | None) -> CreativeInput:
        return CreativeInput(
            creative=video,
            caption=self.caption,
            planned_datetime=self.planned_datetime,
            sector=self.sector,
            channel=self.channel,
            duration_s=None if video else self.duration_s,
            use_vlm=self.use_vlm and video is not None,
        )


class ComparedCreative(BaseModel):
    """Um dos criativos da comparação."""

    caption: Caption
    planned_datetime: datetime
    duration_s: float | None = Field(None, gt=0, le=180)
    video: int | None = Field(
        None, ge=0, description="Posição do vídeo na lista de arquivos enviados"
    )


class RankingRequest(BaseModel):
    """Criativos do mesmo canal, para ordenar. Saem com o nome `criativo N`,
    na ordem em que entraram."""

    creatives: list[ComparedCreative] = Field(..., min_length=2, max_length=4)
    sector: Sector
    channel: ChannelInfo
    use_vlm: bool = False
    with_llm: bool = Field(True, description="Explicação pelo LLM local (Ollama)")

    def to_inputs(self, videos: list[str]) -> list[CreativeInput]:
        return [
            PredictionRequest(
                caption=creative.caption,
                planned_datetime=creative.planned_datetime,
                sector=self.sector,
                channel=self.channel,
                duration_s=creative.duration_s,
                use_vlm=self.use_vlm,
            )
            .to_input(None if creative.video is None else videos[creative.video])
            .model_copy(update={"creative_id": f"criativo {number}"})
            for number, creative in enumerate(self.creatives, 1)
        ]


class BacktestRequest(BaseModel):
    """Canal fora do treino cujos últimos Shorts serão previstos de novo."""

    channel_id: str
    count: int = Field(5, ge=2, le=8, description="Quantos Shorts, dos mais recentes")
    use_video: bool = Field(True, description="Usa o vídeo dos que foram baixados")
    use_vlm: bool = Field(
        False, description="Avaliação do vídeo por IA, pela API do Google"
    )


class PublishedShort(BaseModel):
    """Short já publicado, com o que o modelo previa e o que aconteceu."""

    title: str
    likes: int
    prediction: Prediction


class Backtest(BaseModel):
    """Previsto × real, na ordem em que o modelo pôs os Shorts."""

    shorts: list[PublishedShort]
    pairs_right: int
    pairs_total: int

"""Agente em LangGraph que avalia criativos antes da publicação.

Fluxo fixo, um nó por ferramenta:

    extrair → prever → comparáveis → explicar → ordenar (se houver mais de um)

O nó de extração roda, para cada criativo com vídeo, os mesmos passos da base
de treino (frames, transcrição, sinais, embeddings e, se autorizada, a
rubrica do extrator); a previsão usa esses atributos.

O número sempre vem do modelo treinado (`predict.service`). O LLM local só
escreve a explicação em linguagem natural, a partir dos fatores, do
intervalo, do sinal de confiança e dos comparáveis que as ferramentas
devolveram; a instrução proíbe inventar ou alterar números. Sem o LLM
disponível, a explicação cai para um texto padrão e o resto funciona igual.

O LLM é configurável por `CREATIVE_PREDICTOR_LLM` (padrão `gemma4:12b`, no
Ollama).

    from creative_predictor.agent.graph import analyze
    result = analyze([CreativeInput(...), CreativeInput(...)])

O diagrama do grafo (Mermaid, gerado do próprio código) sai com:

    uv run python -m creative_predictor.agent.graph --mermaid
"""

import json
import os
import re
from typing import TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph
from scipy.stats import norm

from creative_predictor.predict import service
from creative_predictor.predict.schemas import (
    CreativeInput,
    Driver,
    Prediction,
    Ranking,
    with_names,
)

DEFAULT_LLM = "gemma4:12b"

EXPLAIN_PROMPT = """Você explica, em português e em até 5 frases, a previsão de \
desempenho de um YouTube Short antes da publicação, para um time de marketing.
Use SOMENTE os dados abaixo. Não invente nem altere números; cite os valores \
como estão, com a mesma unidade. A previsão é de curtidas, não de \
visualizações. Diga o que puxa a previsão para cima e para baixo, usando só as \
listas de fatores: o intervalo é a incerteza, não um fator. Se um fator não tem \
valor, cite só o nome. Mencione a incerteza quando houver baixa confiança. Não \
use listas.

Dados (JSON):
{data}"""

RANK_PROMPT = """Você compara criativos de YouTube Shorts antes da publicação, \
em português e em até 5 frases, para um time de marketing. Use SOMENTE os dados \
abaixo, sem inventar ou alterar números, e cite os valores com a mesma \
unidade. A previsão é de curtidas, não de visualizações. Comece pela conclusão \
que está nos dados, sem contradizê-la, e diga o que pesou em cada criativo. \
Se um fator não tem valor, cite só o nome. \
Chame cada um pelo nome que está em "criativo".

Dados (JSON, do maior para o menor desempenho previsto):
{data}"""


BAND_LABELS = {
    "abaixo": "abaixo do normal do canal",
    "na_media": "na média do canal",
    "acima": "acima da média do canal",
    "viral": "muito acima da média (viral)",
}
# Fatores cujo valor faz sentido para quem lê; nos demais (escalas internas
# do modelo) o LLM recebe só o nome e o sentido do efeito.
READABLE_VALUES = {
    "local_weekday",
    "duration_s",
    "local_hour",
    "title_chars",
    "title_hashtags",
    "title_emojis",
    "n_tags",
    "days_since_prev",
    "posts_prev_30d",
    "face_frames_share",
    "face_in_hook",
    "text_frames_share",
    "text_in_hook",
    "cuts",
    "cuts_per_10s",
    "first_cut_s",
    "speech_words_per_second",
    "speech_language",
}
SHARES = {"face_frames_share", "text_frames_share"}
UNITS = {
    "duration_s": "segundos",
    "local_hour": "horas",
    "title_chars": "caracteres",
    "posts_prev_30d": "Shorts",
    "first_cut_s": "segundos",
}
WEEKDAYS = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]


def _factor(driver: Driver) -> dict:
    """Nome do fator e, se fizer sentido para quem lê, o valor com a unidade.

    A unidade nunca vai no nome: com "idade do canal (dias)" e sem o valor, o
    LLM já inventou o número de dias.
    """
    name = re.sub(r" \((?!0–10)[^)]*\)$", "", driver.label)
    readable = driver.feature in READABLE_VALUES or driver.feature.startswith("vlm_")
    if not readable or not driver.value:
        return {"fator": name}
    if driver.feature == "days_since_prev":
        days = round(float(driver.value))
        shown = {0: "menos de 1 dia", 1: "1 dia"}.get(days, f"{_number(days)} dias")
        return {"fator": "tempo desde o Short anterior", "valor": shown}
    if driver.feature == "local_weekday":
        return {"fator": name, "valor": WEEKDAYS[int(float(driver.value))]}
    if driver.feature in SHARES:
        return {"fator": name, "valor": f"{100 * float(driver.value):.0f}%"}
    value = driver.value
    if re.fullmatch(r"-?\d+\.\d+", value):
        value = value.replace(".", ",")
    unit = UNITS.get(driver.feature)
    return {"fator": name, "valor": f"{value} {unit}" if unit else value}


def _number(value: float, digits: int = 0) -> str:
    """Número como na tela, em português: 1.564 ou 0,9."""
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


class AgentState(TypedDict, total=False):
    inputs: list[CreativeInput]
    media: list[dict | None]
    predictions: list[Prediction]
    ranking: Ranking | None


_llm_cache: dict[str, object] = {}


def _llm():
    """LLM local do Ollama, ou None se não estiver disponível.

    O modelo que respondeu fica guardado; uma falha não fica, para a próxima
    chamada tentar de novo (ex.: Ollama iniciado depois).
    """
    name = os.getenv("CREATIVE_PREDICTOR_LLM", DEFAULT_LLM)
    if name in _llm_cache:
        return _llm_cache[name]
    try:
        from langchain_ollama import ChatOllama

        model = ChatOllama(model=name, temperature=0.2, reasoning=False)
        model.invoke("ok")  # falha cedo se o Ollama ou o modelo não existir
        _llm_cache[name] = model
        return model
    except Exception:  # noqa: BLE001 (sem LLM, a explicação usa o texto padrão)
        return None


def _ask(llm, prompt: str) -> str:
    """Texto do LLM, ou vazio se ele falhar no meio (Ollama parado, tempo
    esgotado): os números já estão prontos e a explicação padrão fica."""
    try:
        return llm.invoke(prompt).content.strip()
    except Exception:  # noqa: BLE001 (a explicação cai para o texto padrão)
        return ""


def _summary(prediction: Prediction) -> dict:
    """O que o LLM pode usar: números já calculados, sem nada a inventar.

    Os números vão prontos para o texto e com a unidade: sem ela, o LLM já
    escreveu o intervalo como "vezes a mediana".
    """
    low, high = _number(prediction.interval_low), _number(prediction.interval_high)
    relative = _number(prediction.relative_to_channel, 1)
    return {
        "curtidas_previstas": f"{_number(prediction.predicted_metric)} curtidas",
        "intervalo_80": f"de {low} a {high} curtidas",
        "vezes_a_mediana_do_canal": f"{relative} vezes a mediana de curtidas do canal",
        "faixa": BAND_LABELS[prediction.band],
        "baixa_confianca": prediction.confidence_flag,
        "motivos_da_baixa_confianca": prediction.confidence_reasons,
        "fatores_que_aumentam": [
            _factor(d) for d in prediction.top_drivers if d.direction == "aumenta"
        ],
        "fatores_que_reduzem": [
            _factor(d) for d in prediction.top_drivers if d.direction == "reduz"
        ],
        "atributos_do_video": {
            name: _number(value, 2) if isinstance(value, float) else value
            for name, value in prediction.attributes.items()
        },
        "comparaveis": [
            {
                "titulo": c.title,
                "vezes_a_mediana_do_seu_canal": _number(c.relative_to_channel, 1),
            }
            for c in prediction.comparables[:3]
        ],
    }


# Até 55 vitórias em 100, a tela e o texto falam em empate.
TIE_SHARE = 0.555
_FUTURES = norm.ppf((np.arange(100) + 0.5) / 100)


def _futures(p: Prediction) -> np.ndarray:
    """Curtidas (em log) de 100 futuros, como em `frontend/src/lib/futures.ts`:
    uma normal com um desvio para cada lado do intervalo de 80%."""
    center = np.log1p(p.predicted_metric)
    below = max(center - np.log1p(p.interval_low), 0) / norm.ppf(0.9)
    above = max(np.log1p(p.interval_high) - center, 0) / norm.ppf(0.9)
    return np.maximum(center + _FUTURES * np.where(_FUTURES < 0, below, above), 0)


def _conclusion(ordered: list[Prediction]) -> str:
    """Quem ganha e com que clareza, decidido aqui e não pelo LLM, para o texto
    não discordar da tela."""
    if len(ordered) < 2:
        return ""
    first, second = ordered[:2]
    # "o criativo 1", mas só "nome.mp4" para um nome escolhido por quem chama.
    one, other = (
        f"o {p.creative_id}" if p.creative_id.startswith("criativo") else p.creative_id
        for p in (first, second)
    )
    likes = [p.predicted_metric for p in ordered]
    gaps = np.subtract.outer(_futures(first), _futures(second))
    share = (gaps > 0).mean() + (gaps == 0).mean() / 2
    if likes == sorted(likes, reverse=True) and max(share, 1 - share) < TIE_SHARE:
        return (
            f"empate técnico entre {one} e {other}: "
            "não há diferença clara entre os dois"
        )
    if first.interval_low <= second.interval_high:
        return (
            f"{one} tende a render mais, mas a diferença não é clara: "
            f"o intervalo dele cruza com o do outro"
        )
    return f"{one} tende a render mais, e a diferença é clara"


def _comparison(ordered: list[Prediction]) -> dict:
    """O que o LLM recebe para comparar: a conclusão e os criativos, com nome."""
    return {
        "conclusao": _conclusion(ordered),
        "criativos": [{"criativo": p.creative_id} | _summary(p) for p in ordered],
    }


def extract(state: AgentState) -> AgentState:
    """Atributos do vídeo de cada criativo (None quando não há arquivo).

    Uma URL é baixada aqui, uma vez; os nós seguintes recebem o criativo com o
    caminho local (ou sem vídeo, se o download falhou, com o aviso em `notes`).
    """
    inputs, media = [], []
    for item in state["inputs"]:
        item, notes = service.local_creative(item)
        found = service.creative_media(item)
        if notes:
            found = {"record": {}, "vectors": {}, "notes": notes}
        inputs.append(item)
        media.append(found)
    return {"inputs": inputs, "media": media}


def predict(state: AgentState) -> AgentState:
    return {
        "predictions": [
            service.predict_creative(item, with_comparables=False, media=media)
            for item, media in zip(state["inputs"], state["media"], strict=True)
        ]
    }


def comparables(state: AgentState) -> AgentState:
    predictions = [
        p.model_copy(update={"comparables": service.comparables(item)})
        for p, item in zip(state["predictions"], state["inputs"], strict=True)
    ]
    return {"predictions": predictions}


def explain(state: AgentState) -> AgentState:
    llm = _llm()
    if llm is None:
        return {}
    predictions = []
    for p in state["predictions"]:
        prompt = EXPLAIN_PROMPT.format(data=json.dumps(_summary(p), ensure_ascii=False))
        text = _ask(llm, prompt)
        if text:
            p = p.model_copy(update={"explanation": text, "explained_by_llm": True})
        predictions.append(p)
    return {"predictions": predictions}


def rank(state: AgentState) -> AgentState:
    ordered = sorted(
        state["predictions"], key=lambda p: p.relative_to_channel, reverse=True
    )
    best = ordered[0]
    text = (
        f"Melhor previsão: {best.creative_id} "
        f"({best.relative_to_channel:.2f}× a mediana do canal)."
    )
    llm = _llm()
    written = ""
    if llm is not None:
        data = json.dumps(_comparison(ordered), ensure_ascii=False)
        written = _ask(llm, RANK_PROMPT.format(data=data))
    ranking = Ranking(
        predictions=ordered,
        explanation=written or text,
        explained_by_llm=bool(written),
    )
    return {"ranking": ranking}


def _route(state: AgentState) -> str:
    return "rank" if len(state["predictions"]) > 1 else END


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("extract", extract)
    graph.add_node("predict", predict)
    graph.add_node("comparables", comparables)
    graph.add_node("explain", explain)
    graph.add_node("rank", rank)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "predict")
    graph.add_edge("predict", "comparables")
    graph.add_edge("comparables", "explain")
    graph.add_conditional_edges("explain", _route, ["rank", END])
    graph.add_edge("rank", END)
    return graph.compile()


def analyze(inputs: list[CreativeInput]) -> Ranking:
    """Avalia um ou mais criativos; com mais de um, devolve também o ranking."""
    state = build_graph().invoke({"inputs": with_names(inputs), "ranking": None})
    if state.get("ranking") is not None:
        return state["ranking"]
    return Ranking(predictions=state["predictions"])


def mermaid() -> str:
    """Diagrama Mermaid do grafo compilado (o mesmo de `docs/agent.md`)."""
    return build_graph().get_graph().draw_mermaid()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Agente de previsão de criativos")
    parser.add_argument("--mermaid", action="store_true", help="imprime o grafo")
    if parser.parse_args().mermaid:
        print(mermaid())

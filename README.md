# Creative Performance Predictor

Português · [English](README.en.md)

[![CI](https://github.com/gnfes/galaxies-creative-performance-predictor/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gnfes/galaxies-creative-performance-predictor/actions/workflows/ci.yml)

Prevê, **antes da publicação**, quantas curtidas um YouTube Short de moda, beleza ou automotivo vai receber em relação ao histórico do próprio canal. A previsão vem com margem de erro, sinal de baixa confiança, ranking entre criativos e explicação.

O número sai de um modelo treinado com cerca de 30 mil Shorts reais; o LLM só explica. Projeto Inteli Academy × Galaxies.

![Tela inicial do app: cada estrela mostra quantas curtidas um Short teve, e os pontos, 100 resultados que o modelo simulou para ele. O Short em destaque tinha 4.047 curtidas previstas e fez 2.457](docs/images/tela-previsao.png)

## Resultados

Teste com Shorts brasileiros de junho a agosto de 2026, publicados depois de todos os usados no treino e na validação.

| O que foi medido | Modelo | Referência |
|---|---:|---:|
| Pares de Shorts do mesmo canal na ordem certa (2.821 Shorts) | **62%** | 50%, mediana do canal |
| A mesma medida contra um LLM sem o modelo (198 Shorts) | **67%** | 50%, LLM |
| Erro absoluto médio, em log (2.821 Shorts) | **0,653** | 0,702, mediana do canal |
| Curtidas reais dentro do intervalo de 80% | **79,7%** | 80%, alvo |

O modelo serve para **escolher entre criativos do mesmo canal**, não para cravar o número de curtidas. Ele erra mais em canais que ficaram muito tempo sem postar e em campanhas impulsionadas, e não prevê virais. A avaliação completa está em [`docs/results.md`](docs/results.md).

## Como funciona

```mermaid
flowchart LR
    A[Criativo: vídeo, legenda,<br/>data, canal, setor] --> B[Extração<br/>frames, Whisper, sinais,<br/>embeddings, rubrica opcional]
    B --> C[Features<br/>mesmo código do treino]
    H[Histórico do canal<br/>base, entrada ou API] --> C
    C --> D[Modelo LightGBM<br/>previsão + intervalo + SHAP]
    D --> E[Comparáveis<br/>Shorts parecidos]
    E --> F[Explicação<br/>LLM local]
    F --> G[Ranking]
    G --> O[Saída em Pydantic]
```

- **Dados**: 30.187 Shorts de 87 canais, coletados pela YouTube Data API, com vídeo e áudio processados em 9.662 deles.
- **Modelo**: LightGBM sobre metadados, texto, sinais do vídeo e do áudio e embeddings, com intervalo calibrado (CQR) e fatores por SHAP.
- **Agente**: LangGraph com um LLM local, exposto como função Python e servidor MCP, para a persona sintética da Galaxies consumir.
- **Sem vazamento do futuro**: treino, validação e teste separados no tempo, e o histórico de cada canal só usa Shorts com 30 dias ou mais.

## Começar

Precisa de [uv](https://docs.astral.sh/uv/), Python 3.12 e `ffmpeg`; no macOS, também de `brew install libomp`. A tela usa [Node.js](https://nodejs.org/) 20.19 ou mais novo.

```bash
uv sync --extra web
uv run python -m creative_predictor.predict.bundle --download   # modelo treinado
npm --prefix frontend ci && npm --prefix frontend run build     # tela em React
uv run --extra web python -m creative_predictor.api             # http://127.0.0.1:8000
```

Para prever criativos de um canal, preencha `YOUTUBE_API_KEY` no `.env` (modelo em `.env.example`): a base coletada não é redistribuída, e o histórico vem da API. A primeira previsão baixa cerca de 3 GB de modelo de embeddings.

```python
from datetime import datetime
from creative_predictor.predict.schemas import ChannelInfo, CreativeInput
from creative_predictor.predict.service import predict_creative

prediction = predict_creative(
    CreativeInput(
        creative="campanha/look_do_dia.mp4",  # opcional: caminho ou URL
        caption="Look do dia: jeans, camisa branca e tênis",
        planned_datetime=datetime(2026, 10, 20, 18, 0),
        sector="moda",
        channel=ChannelInfo(channel_id="UC..."),
    )
)
print(prediction.predicted_metric, prediction.interval_low, prediction.interval_high)
```

O agente completo, o servidor MCP e o passo a passo para refazer a base estão em [`docs/usage.md`](docs/usage.md).

## Documentação

| Documento | Conteúdo |
|---|---|
| [Resultados e metodologia](docs/results.md) | Escolha do modelo, avaliação, limitações e próximos passos |
| [Model card](docs/model.md) | Uso pretendido, métricas e ressalvas |
| [Base de dados](docs/dataset.md) | Coleta, critérios, esquema e licença |
| [Arquitetura](docs/architecture.md) | Pipeline, mapa do código e decisões |
| [Agente](docs/agent.md) | O grafo, nó a nó |
| [Instalação e uso](docs/usage.md) | Requisitos, exemplos e reprodução |
| [Roteiro da demonstração](docs/demo-guide.md) | Apresentação de 6 a 8 minutos |

Análises em [`notebooks/`](notebooks/) e resultados agregados em [`reports/`](reports/).

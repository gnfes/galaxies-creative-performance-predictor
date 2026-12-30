# Instalação e uso

Português · [English](usage.en.md)

Como instalar o projeto, prever um criativo, abrir a demonstração e refazer a base do zero. O resumo do projeto está no [README](../README.md).

Requisitos:

- [uv](https://docs.astral.sh/uv/) e Python 3.12 (`uv sync` instala as dependências).
- macOS: a LightGBM precisa da biblioteca OpenMP do sistema:
  ```bash
  brew install libomp
  ```
- `ffmpeg` no PATH, para frames e áudio.
- [Ollama](https://ollama.com) com `gemma4:12b`, para a explicação em texto (opcional: sem ele, a explicação usa um texto padrão).
- Chaves no `.env` (modelo em `.env.example`): `YOUTUBE_API_KEY` para coletar e buscar o histórico de canais novos; `GEMINI_API_KEY` só para refazer a extração de atributos.

Instalação e modelo treinado:

```bash
uv sync
uv run python -m creative_predictor.predict.bundle --download
```

O modelo (2,8 MB) vem anexado à [release do GitHub](https://github.com/gnfes/galaxies-creative-performance-predictor/releases); o comando confere o hash antes de gravá-lo em `data/models/`. A base coletada não vai para o repositório: sem ela, o histórico de cada canal vem da API do YouTube (`YOUTUBE_API_KEY`), e ficam indisponíveis os Shorts parecidos e a demonstração com canais fora do treino, da qual a tela mostra só as previsões já gravadas. Na primeira previsão, o EmbeddingGemma 2 é baixado do Hugging Face (cerca de 3 GB).

Previsão de um criativo (Python):

```python
from datetime import datetime
from creative_predictor.predict.schemas import ChannelInfo, CreativeInput
from creative_predictor.predict.service import predict_creative

prediction = predict_creative(
    CreativeInput(
        creative="campanha/look_do_dia.mp4",  # opcional: caminho ou URL (inclusive do YouTube)
        caption="Look do dia: jeans, camisa branca e tênis",
        planned_datetime=datetime(2026, 10, 20, 18, 0),  # horário local do canal
        sector="moda",
        channel=ChannelInfo(channel_id="UC..."),
        use_vlm=False,  # True envia frames e transcrição à API do Google (rubrica)
    )
)
print(prediction.predicted_metric, prediction.interval_low, prediction.interval_high)
print(prediction.blocks_used, prediction.top_drivers[0].label)
```

Agente completo (extração, previsão, comparáveis, explicação e ranking):

```python
from creative_predictor.agent.graph import analyze

ranking = analyze([criativo_a, criativo_b])
```

Servidor MCP (stdio ou HTTP):

```bash
uv run python -m creative_predictor.mcp_server
uv run python -m creative_predictor.mcp_server --http 8000
```

Tela em React, com [Node.js](https://nodejs.org/) 20.19+ ou 22.12+: prever um criativo, comparar criativos, ver previsto × real e consultar os resultados. Abre em `http://127.0.0.1:8000`; sem a API, mostra previsões já gravadas:

```bash
npm --prefix frontend ci && npm --prefix frontend run build
uv run --extra web python -m creative_predictor.api
```

Tela de demonstração (Streamlit, dependência opcional `app`): prever um criativo, comparar criativos, ver previsto × real em canais fora do treino e consultar os resultados. Roda localmente e abre no navegador:

```bash
uv sync --extra app
uv run --extra app python -m creative_predictor.app
```

Roteiro de 6 a 8 minutos para apresentar a tela: [`docs/demo-guide.md`](demo-guide.md).

Demonstração com canais fora do treino (relatório em `reports/demo.md`):

```bash
uv run python -m creative_predictor.demo
```

Refazer tudo a partir da coleta:

```bash
uv run python -m creative_predictor.collect.shorts                     # metadados
uv run python -m creative_predictor.collect.media                      # vídeos
uv run python -m creative_predictor.features.extract local --follow    # frames, transcrição, sinais
uv run python -m creative_predictor.features.extract embed --follow    # embeddings
uv run python -m creative_predictor.features.extract vlm --follow      # rubrica do modelo de visão
uv run python -m creative_predictor.model.train --text-embeddings      # experimentos de metadados e texto
uv run python -m creative_predictor.model.multimodal                   # ganho por bloco
uv run python -m creative_predictor.predict.bundle                     # modelo salvo
```

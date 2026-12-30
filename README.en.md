# Creative Performance Predictor

[Português](README.md) · English

[![CI](https://github.com/gnfes/galaxies-creative-performance-predictor/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gnfes/galaxies-creative-performance-predictor/actions/workflows/ci.yml)

Predicts, **before publication**, how many likes a fashion, beauty or automotive YouTube Short will get relative to its own channel's history. Each prediction comes with a margin of error, a low-confidence flag, a ranking across creatives and an explanation.

The number comes from a model trained on about 30,000 real Shorts; the LLM only explains it. An Inteli Academy × Galaxies project.

![Home screen of the app, in Portuguese: each star shows how many likes a Short got, and the dots, 100 results the model simulated for it. The highlighted Short was predicted at 4,047 likes and got 2,457](docs/images/tela-previsao.png)

## Results

Tested on Brazilian Shorts from June to August 2026, published after everything used for training and validation.

| What was measured | Model | Reference |
|---|---:|---:|
| Same-channel pairs of Shorts in the right order (2,821 Shorts) | **62%** | 50%, channel median |
| Same measure against an LLM without the model (198 Shorts) | **67%** | 50%, LLM |
| Mean absolute error, in log (2,821 Shorts) | **0.653** | 0.702, channel median |
| Actual likes inside the 80% interval | **79.7%** | 80%, target |

The model is meant for **choosing between creatives from the same channel**, not for pinning down the exact number of likes. It errs more on channels that went a long time without posting and on boosted campaigns, and it does not predict viral hits. The full evaluation is in [`docs/results.en.md`](docs/results.en.md).

## How it works

```mermaid
flowchart LR
    A[Creative: video, caption,<br/>date, channel, sector] --> B[Extraction<br/>frames, Whisper, signals,<br/>embeddings, optional rubric]
    B --> C[Features<br/>same code as training]
    H[Channel history<br/>dataset, input or API] --> C
    C --> D[LightGBM model<br/>prediction + interval + SHAP]
    D --> E[Comparables<br/>similar Shorts]
    E --> F[Explanation<br/>local LLM]
    F --> G[Ranking]
    G --> O[Pydantic output]
```

- **Data**: 30,187 Shorts from 87 channels, collected through the YouTube Data API, with video and audio processed for 9,662 of them.
- **Model**: LightGBM on metadata, text, video and audio signals and embeddings, with a calibrated interval (CQR) and SHAP drivers.
- **Agent**: LangGraph with a local LLM, exposed as a Python function and an MCP server, for Galaxies' synthetic persona to consume.
- **No leakage from the future**: training, validation and test are split in time, and each channel's history only uses Shorts that are at least 30 days old.

## Getting started

You need [uv](https://docs.astral.sh/uv/), Python 3.12 and `ffmpeg`; on macOS, also `brew install libomp`. The screen uses [Node.js](https://nodejs.org/) 20.19+ or 22.12+.

```bash
uv sync --extra web
uv run python -m creative_predictor.predict.bundle --download   # trained model
npm --prefix frontend ci && npm --prefix frontend run build     # React screen
uv run --extra web python -m creative_predictor.api             # http://127.0.0.1:8000
```

To predict creatives for a channel, set `YOUTUBE_API_KEY` in `.env` (template in `.env.example`): the collected dataset is not redistributed, so the history comes from the API. The first prediction downloads about 3 GB of embedding model.

```python
from datetime import datetime
from creative_predictor.predict.schemas import ChannelInfo, CreativeInput
from creative_predictor.predict.service import predict_creative

prediction = predict_creative(
    CreativeInput(
        creative="campaign/outfit_of_the_day.mp4",  # optional: path or URL
        caption="Look do dia: jeans, camisa branca e tênis",
        planned_datetime=datetime(2026, 10, 20, 18, 0),
        sector="moda",
        channel=ChannelInfo(channel_id="UC..."),
    )
)
print(prediction.predicted_metric, prediction.interval_low, prediction.interval_high)
```

The full agent, the MCP server and the steps to rebuild the dataset are in [`docs/usage.en.md`](docs/usage.en.md).

## Documentation

| Document | Contents |
|---|---|
| [Results and methodology](docs/results.en.md) | Model choice, evaluation, limitations and next steps |
| [Model card](docs/model.en.md) | Intended use, metrics and caveats |
| [Dataset](docs/dataset.en.md) | Collection, criteria, schema and license |
| [Architecture](docs/architecture.en.md) | Pipeline, code map and decisions |
| [Agent](docs/agent.en.md) | The graph, node by node |
| [Installation and usage](docs/usage.en.md) | Requirements, examples and reproduction |
| [Demo guide](docs/demo-guide.en.md) | A 6 to 8 minute presentation |

Analyses in [`notebooks/`](notebooks/) and aggregated results in [`reports/`](reports/) (both in Portuguese).

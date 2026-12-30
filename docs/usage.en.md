# Installation and usage

[Português](usage.md) · English

How to install the project, predict a creative, open the demo and rebuild the dataset from scratch. The project summary is in the [README](../README.en.md).

Requirements:

- [uv](https://docs.astral.sh/uv/) and Python 3.12 (`uv sync` installs the dependencies).
- macOS: LightGBM needs the system OpenMP library:
  ```bash
  brew install libomp
  ```
- `ffmpeg` on the PATH, for frames and audio.
- [Ollama](https://ollama.com) with `gemma4:12b`, for the text explanation (optional: without it, the explanation uses a default text).
- Keys in `.env` (template in `.env.example`): `YOUTUBE_API_KEY` to collect data and fetch the history of new channels; `GEMINI_API_KEY` only to redo the attribute extraction.

Installation and trained model:

```bash
uv sync
uv run python -m creative_predictor.predict.bundle --download
```

The model (2.8 MB) is attached to the [GitHub release](https://github.com/gnfes/galaxies-creative-performance-predictor/releases); the command checks its hash before saving it to `data/models/`. The collected dataset is not in the repository: without it, each channel's history comes from the YouTube API (`YOUTUBE_API_KEY`), and similar Shorts and the demo with channels outside training are unavailable; of the demo, the screen shows only the predictions already recorded. On the first prediction, EmbeddingGemma 2 is downloaded from Hugging Face (about 3 GB).

Predicting a creative (Python):

```python
from datetime import datetime
from creative_predictor.predict.schemas import ChannelInfo, CreativeInput
from creative_predictor.predict.service import predict_creative

prediction = predict_creative(
    CreativeInput(
        creative="campaign/outfit_of_the_day.mp4",  # optional: path or URL (YouTube included)
        caption="Look do dia: jeans, camisa branca e tênis",
        planned_datetime=datetime(2026, 10, 20, 18, 0),  # channel's local time
        sector="moda",
        channel=ChannelInfo(channel_id="UC..."),
        use_vlm=False,  # True sends frames and transcript to Google's API (rubric)
    )
)
print(prediction.predicted_metric, prediction.interval_low, prediction.interval_high)
print(prediction.blocks_used, prediction.top_drivers[0].label)
```

Full agent (extraction, prediction, comparables, explanation and ranking):

```python
from creative_predictor.agent.graph import analyze

ranking = analyze([creative_a, creative_b])
```

MCP server (stdio or HTTP):

```bash
uv run python -m creative_predictor.mcp_server
uv run python -m creative_predictor.mcp_server --http 8000
```

React screen, with [Node.js](https://nodejs.org/) 20.19+ or 22.12+: predict a creative, compare creatives, see predicted × real and browse the results. It opens at `http://127.0.0.1:8000`; without the API, it shows predictions already recorded:

```bash
npm --prefix frontend ci && npm --prefix frontend run build
uv run --extra web python -m creative_predictor.api
```

Demo screen (Streamlit, optional `app` dependency): predict a creative, compare creatives, see predicted × real on channels outside training, and browse the results. It runs locally and opens in the browser:

```bash
uv sync --extra app
uv run --extra app python -m creative_predictor.app
```

A 6 to 8 minute script to present the screen: [`docs/demo-guide.en.md`](demo-guide.en.md).

Demo with channels outside training (report in `reports/demo.md`):

```bash
uv run python -m creative_predictor.demo
```

Redo everything from the collection:

```bash
uv run python -m creative_predictor.collect.shorts                     # metadata
uv run python -m creative_predictor.collect.media                      # videos
uv run python -m creative_predictor.features.extract local --follow    # frames, transcript, signals
uv run python -m creative_predictor.features.extract embed --follow    # embeddings
uv run python -m creative_predictor.features.extract vlm --follow      # vision model rubric
uv run python -m creative_predictor.model.train --text-embeddings      # metadata and text experiments
uv run python -m creative_predictor.model.multimodal                   # gain per block
uv run python -m creative_predictor.predict.bundle                     # saved model
```

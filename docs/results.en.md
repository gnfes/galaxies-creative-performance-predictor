# Model, methodology and results

[Português](results.md) · English

Problem scope, modeling choices, full evaluation, limitations and next steps. The summary is in the [README](../README.en.md) and the model card in [`model.en.md`](model.en.md).

## Problem and scope

Galaxies simulates consumer segments with synthetic personas, which today give qualitative feedback on campaign creatives. This project delivers the statistical component: given a creative that has not been published yet, predict how the real audience will react to it and with what margin of error, so the error can be measured after publication.

Scope:

- **Platform**: YouTube Shorts, through the YouTube Data API v3 (official and free).
- **Sectors**: fashion, beauty and automotive, with brand and creator channels.
- **Region**: Brazil is the focus and the only test set; global channels are used for training only.
- **Metric**: likes relative to the channel's own median. Views were left out: YouTube changed how Shorts views are counted on 03/31/2025 (every play or replay now counts), and brand channel views include paid media.
- **Prediction time**: before publication, without any metric from the post itself (views, likes and comments only exist after publishing and are not features).

## Models and settings

- **Target**: `log((likes + 1) / (median + 1))`, with the median likes of the channel's 20 Shorts published at least 30 days earlier. The 30-day gap ensures the history only has settled likes, the same ones available when predicting a new creative.
- **Model**: LightGBM with Huber loss (chosen on validation), early stopping on the temporal validation set, and refitting on every Short for the saved model. A single model with every block: since most of the dataset has no extracted video, it learns with empty fields and predicts creatives with text only, with video and no rubric, or with everything.
- **Rubric at prediction time**: optional (`use_vlm`). It sends frames and transcript to Google's free API, which may use the data for training; for confidential creatives, the prediction uses the signals and embeddings, computed locally.
- **80% interval**: quantile regression (P10 and P90) with conformal calibration (CQR) on validation.
- **Interval for risky Shorts**: stale history (reference Shorts older than 180 days, in median) and a declining channel (the 5 latest settled Shorts below ~60% of the median and fewer posts in the last 90 days) get their own conformal margin, calibrated on them only: the model errs more in these cases.
- **Bands**: below, average, above and viral, split by the P25, P75 and P95 quantiles of the training target (in the saved model, 0.56×, 1.70× and 7.4× the channel median).
- **Low-confidence flag**: channel with fewer than 10 settled Shorts, interval wider than 80% of the validation ones, channel outside the training dataset, stale history or declining channel. Thresholds were chosen on validation ([`model/confidence.py`](../src/creative_predictor/model/confidence.py)).
- **Features**, in blocks:
  - metadata: channel history (size, recent performance, posting rhythm, usual duration, age), format (duration, category), local time, text counts and title embedding;
  - video and audio signals: brightness, contrast, saturation, colorfulness, faces (YuNet), on-screen text (EasyOCR), motion, scene cuts (ffmpeg), audio energy and silence, speech density (faster-whisper);
  - embeddings: frames, audio and transcript with EmbeddingGemma 2, reduced with PCA (the thumbnail is downloaded but does not enter the model: the visual part comes from the 8 frames);
  - vision model rubric: hook, face, product, text and editing, audio, aesthetics and message, with per-sector adaptations, answered by `gemma-4-31b-it` from 8 frames and the transcript.
- **Extractor choice**: benchmark on 28 Shorts against the reference `gemini-3.5-flash-lite` with the full video ([`reports/vlm_benchmark.csv`](../reports/vlm_benchmark.csv)). `gemma-4-31b-it` was the closest to the reference and has open weights. The public dataset went through the free API, and the prediction calls the same API; with open weights, Galaxies can run the model locally for confidential creatives, but that switch is not implemented yet (see [Next steps](#next-steps)).
- **Agent**: LangGraph with the local `gemma4:12b` (configurable through `CREATIVE_PREDICTOR_LLM`).
- **Experiment tracking**: local MLflow (`mlflow.db` and `mlartifacts/` at the root, outside git, recreated when the experiments run) and versioned summaries in `reports/`.

### Choices relative to the tools suggested in the brief

| Suggestion | What the project uses | Why |
|---|---|---|
| MediaPipe (faces) | YuNet, from OpenCV itself | MediaPipe and PySceneDetect each bring another OpenCV distribution, and all three install the same `cv2` module; only the OpenCV that EasyOCR already uses stayed |
| PySceneDetect (scene cuts) | ffmpeg's `scdet` filter | Same conflict; ffmpeg is already required for frames and audio |
| Optical flow (motion) | Mean difference between consecutive frames, at 2 frames per second, over the video and the hook | Cheaper for ~9.7k videos; it measures how much the image changes, without separating camera motion from motion in the scene |
| YOLO (product and person) | Person: faces through YuNet. Featured product, demonstration and before/after: fields of the vision model rubric | A detector's generic classes do not say whether the product is the focus of the video, which is what the rubric asks; the whole rubric already adds little on top of signals and embeddings |
| CLIP or SigLIP (frames), CLAP (audio), sentence-transformers (text) | EmbeddingGemma 2 for frames, audio, transcript and title | A single open model with image, audio and text in the same space |
| Clustering the rubric descriptors (K-Means) | The free-text descriptors (`elementos_video_top5`, `elementos_audio_top5`, hook) are extracted and stored, but do not become features | The whole rubric's gain was small; left for the next steps |
| SMTPD and MicroLens as reference | Not used; the whole dataset was collected through the YouTube API | SMTPD's strength is popularity in the first 30 days, out of scope (prediction before publication); MicroLens is meant for full-video embeddings, an extension. The own dataset has the project's scope: fashion, beauty and automotive Shorts, centered on Brazil |
| Counts in log | Counts on the original scale | LightGBM splits on thresholds, which do not change under monotonic transformations |
| `channel_stats` (subscribers) as input | The channel's like history (`channel_id` or `history`) | Subscribers from the API are those of the collection date, not of publication; they only enter the baseline |
| Tools chosen by the LLM | A fixed flow in the graph (extraction, prediction, comparables, explanation and ranking) | Every prediction goes through the same steps, and the number always comes from the model |

The creative can arrive as a video, as an image (treated as a one-frame video, without audio) or as text only (caption and metadata). The model was trained and evaluated on videos only; the prediction for an image was not evaluated.

### How the final model was chosen

1. **Algorithm and loss**: with the same metadata and text features and the same temporal split, we compared on validation LightGBM with the Huber, L1 and L2 losses, scikit-learn's gradient boosting and a linear regression (Ridge). LightGBM with Huber had the lowest error, and the test set confirmed the order by MAE. The alternatives used default settings, without tuning, so the comparison is indicative ([`reports/model_choice_results.csv`](../reports/model_choice_results.csv), [`model/model_choice.py`](../src/creative_predictor/model/model_choice.py)). LightGBM also accepts empty fields and categories without preprocessing, which matters because two thirds of the dataset have no extracted video. CatBoost and XGBoost were not compared.

   | Model | MAE log on validation | MAE log on test | Pairwise on test |
   |---|---:|---:|---:|
   | **LightGBM, Huber (chosen)** | **0.675** | **0.658** | **0.612** |
   | LightGBM, L2 | 0.678 | 0.668 | 0.609 |
   | LightGBM, L1 | 0.681 | 0.663 | 0.607 |
   | scikit-learn gradient boosting | 0.689 | 0.676 | 0.595 |
   | Linear regression (Ridge) | 0.707 | 0.681 | 0.608 |

2. **Feature blocks**: the gain of each block was measured on the same test subset, with a bootstrap over channels (see [Gain per block](#gain-per-block)). The final model uses every block because the combination improves ranking significantly. The rubric alone has no significant gain and sends data to Google's API; that is why it is optional at prediction time.
3. **Hyperparameters**: fixed (learning rate 0.03, 31 leaves, at least 50 Shorts per leaf, 80% sampling of rows and columns), with early stopping on validation. There was no hyperparameter search.
4. **Saved model**: the same configuration, retrained on every Short with a target.

## Methodology

- **Hypothesis**: the creative's content (text, video and audio) improves the ranking between Shorts of the same channel beyond what the channel's history explains. Null hypothesis: a model with only the channel history ranks just as well. Test: the same model with and without each content block, on the same subset of the temporal test set, with a bootstrap confidence interval over channels.
- **Temporal split** (main): training up to February 2026, validation from March to May, test from June to August with Brazilian channels only.
- **Channel split**: Brazilian channels split into 5 groups, each one left out of training in turn, to measure performance on unseen channels; the 13 demo channels complete this evaluation.
- **Baselines**: the channel's historical median (prediction equal to the median), the channel's recent mean, and a regression of likes on subscribers.
- **Metrics**: MAE in log, MAPE, global and within-channel Spearman, pairwise accuracy between Shorts of the same channel, F1 on the bands (below, average, above, viral), interval coverage.
- **Multimodal gain**: cumulative blocks compared on the same test subset where every block exists.

## Results

Temporal test: Shorts from Brazilian channels published from June to August 2026 (2,821 Shorts from 58 channels), never seen in training or validation. Full analysis in [`notebooks/02_resultados.ipynb`](../notebooks/02_resultados.ipynb) (in Portuguese); records in MLflow and in [`reports/`](../reports/).

### Gain per block

On the 899 test Shorts with every block extracted ([`reports/multimodal_results.csv`](../reports/multimodal_results.csv)):

| Model | MAE log | Within-channel Spearman | Pairwise |
|---|---:|---:|---:|
| Baseline: channel median | 0.727 | n/a | 0.500 |
| Metadata and text | 0.683 | 0.315 | 0.622 |
| + video and audio signals | 0.686 | 0.350 | 0.629 |
| + embeddings (frames, audio, transcript) | 0.673 | 0.371 | 0.644 |
| + extractor rubric (final model) | **0.672** | **0.392** | **0.648** |
| Final model, without the rubric at prediction time | 0.680 | 0.358 | 0.646 |

With a bootstrap over channels (90% interval), the final model beats the metadata and text model by +0.025 in pairwise accuracy (+0.005 to +0.048) and +0.080 in within-channel Spearman (+0.045 to +0.116): the null hypothesis is rejected for ranking. In absolute error, the improvement (−0.011) is not significant. The rubric alone, on top of the signals and embeddings, adds little (+0.021 in Spearman, from −0.002 to +0.042).

### Full test set and unseen channels

| Model | MAE log | MAPE | Global Spearman | Within-channel Spearman | Pairwise | Band F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: channel median | 0.702 | 1.22 | 0.862 | n/a | 0.500 | 0.171 |
| Baseline: channel's recent mean | 0.798 | 1.62 | 0.828 | −0.158 | 0.434 | 0.210 |
| Baseline: regression on subscribers | 1.564 | 6.90 | 0.383 | 0.259 | 0.595 | 0.209 |
| Metadata and text | 0.658 | 0.93 | 0.877 | 0.336 | 0.612 | 0.263 |
| Final model (every block) | **0.653** | **0.93** | **0.879** | **0.375** | **0.620** | **0.267** |
| Metadata and text, unseen channels | 0.689 | 1.05 | 0.869 | 0.275 | 0.593 | 0.222 |

In the full test set, only a third of the Shorts have extracted video; the rest are predicted with metadata and text only. MAPE is the mean percentage error on likes, pulled up by a few Shorts far above the prediction; the median of that error is 48% for the final model, against 54% for the channel median. Global Spearman, on likes, already reaches 0.86 with the channel median alone (above the 0.55 to 0.85 range cited in the literature): it mostly measures channel size. That is why the comparison that matters for choosing creatives is the within-channel one.

Month by month on the test set, the metadata and text model beats the channel median in every month, and the error does not grow over the period: MAE log of 0.683 in June (0.735 for the median), 0.657 in July (0.687) and 0.635 in August (0.686).

### Trained model × LLM without a model

The agent's LLM (`gemma4:12b`) received, for each Short, the 8 frames, the title, the duration, the transcript, the channel median and the channel's latest Shorts with their likes, and guessed the likes ([`model/llm_baseline.py`](../src/creative_predictor/model/llm_baseline.py)). On the same 198 test Shorts:

| Model | MAE log | Median % error | Within-channel Spearman | Pairwise |
|---|---:|---:|---:|---:|
| Baseline: channel median | 0.776 | 57% | n/a | 0.500 |
| LLM without a model | 1.127 | 78% | 0.014 | 0.504 |
| Trained model | **0.701** | **50%** | **0.422** | **0.668** |

The LLM errs more than the channel median and ranks Shorts of the same channel at chance level; the trained model gets two out of three pairs right. The table shows the median percentage error because the LLM's MAPE is not informative: some guesses come out absurdly high ([`reports/llm_baseline_results.csv`](../reports/llm_baseline_results.csv)).

### Interval, confidence and explanation

- **80% interval**: 79.7% coverage on the test set (75.8% without calibration). On risky Shorts (12% of the test set), 78.0% with their own margin, against 71.7% with the single margin. On unseen channels, 78.2% (metadata and text model). By sector: automotive 76.9%, beauty 82.1%, fashion 80.1%.
- **Low confidence**: flags 29.8% of the test set. Flagged Shorts err more (MAE 0.886, against 0.554 for the rest); those with stale history, twice as much (1.23).
- **Agent explanations**: in 100 automatically checked explanations ([`agent/faithfulness.py`](../src/creative_predictor/agent/faithfulness.py)), none of the 516 cited numbers was missing from the data received, all of them cite model factors, and every low-confidence one says so.

### Where the model errs

- **Sector**: fashion is the most predictable (pairwise 0.657), beauty the least (0.592).
- **Channel type**: brands (0.559) err more than creators (0.644).
- **Bands**: the prediction leans toward the center. Of the 2,821 test Shorts, none was predicted as viral (68 were) and only 216 as below normal (802 were), hence the 0.27 F1. The band is a summary; choosing between creatives uses the ranking.
- **Largest errors**: boosted brand campaigns (Renault at 274× the channel median, Dove at 127×), explained by paid media that the data does not show.
- **Factors**: the channel history dominates the prediction (mean absolute contribution of 0.82 in log, against 0.10 for embeddings, 0.05 for signals and 0.03 for the rubric).
- **Demo** with 13 channels outside training (the 5 latest Shorts of each, predicted as if unpublished): 77 of 114 pairs in the right order (68%), in line with the test set. Only 27 of the 61 real like counts fall inside the 80% interval: several of these channels have stale history, the case where the model errs the most ([`reports/demo.md`](../reports/demo.md)).

## Limitations

- The target predicts likes at about 90 days; the API gives a single reading per video, so there is no first-week prediction.
- Paid media: even with boosted channels left out of the dataset, boosted brand campaigns are the model's largest errors.
- Stale history: when a channel stopped posting for a long time, the reference median comes from another period, and the error doubles. This is the case for several demo channels, which stayed out of training precisely because they post little. These Shorts are flagged as low confidence and get a wider interval, but the model does not correct each channel's bias.
- The Shorts playlist used in the collection is not documented by the API.
- Subscribers are those on the collection date, not on the publication date; that is why the model uses the like history, and subscribers only feed the baseline.
- Global channels without a declared country use UTC for local time.
- The multimodal part covers a sample of up to 120 Shorts per channel: 32% of the training rows have extracted video. The extractor's free quota (1 to 4 videos per minute) and YouTube blocks every ~500 downloads limited the volume.
- On macOS, LightGBM and PyTorch don't coexist in the same process; video extraction and prediction embeddings run in a subprocess.
- Prediction time with video: ~30 s of local extraction per creative (plus loading the models on the first call); with the rubric, another 1 to 10 minutes waiting for the free API.

## Next steps

- Local extractor: run `gemma-4-31b-it` (open weights) on Galaxies' machines for confidential creatives, checking that the answers match those of the API used in training.
- Test the thumbnail as a visual input, next to the frames.
- Cluster the rubric's free-text descriptors and test them as features.
- Motion through optical flow, to separate camera motion from motion in the scene.
- Correct the bias of channels with stale history (for example, a time-weighted median).
- Extract video for the whole dataset, not only the sample, so the model learns more from content.
- Comparables by visual embedding and by on-screen text (OCR), not only by title (search over the vectors and texts already extracted).
- Compare LightGBM with CatBoost and XGBoost and search hyperparameters on validation.
- Seasonality: the effect of commercial dates (Mother's Day, Black Friday) and trends over the year.
- Rebuild the global part of the dataset around communities that influence Brazilian content.
- Dynamic training: receive a client's ad dataset in the same schema and train a specialist model.
- Simulation of variations (caption, time, duration) re-scored by the model before publishing.

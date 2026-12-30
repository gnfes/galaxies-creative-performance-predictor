"""Dados gravados que a tela web mostra mesmo sem a API.

Lê `reports/demo.md` (previsto × real de Shorts de canais fora do treino) e
grava o que a tela mostra quando não há API: assim ela abre sem a base, sem o
modelo e até como site estático. As explicações do relatório ficam de fora,
porque comparam dois criativos e não descrevem um só.

Também resume os experimentos (`reports/*.csv`) para a tela de resultados.

Uso:
    uv run python -m creative_predictor.api.recorded
"""

import json
import re

import pandas as pd
import yaml

from creative_predictor import config
from creative_predictor.demo import REPORT_PATH

DATA_DIR = config.ROOT_DIR / "frontend" / "src" / "data"
OUTPUT_PATH = DATA_DIR / "recorded.json"
RESULTS_PATH = DATA_DIR / "results.json"
REPORTS_DIR = config.ROOT_DIR / "reports"
RESULT_COLUMNS = [
    "n",
    "mae_log",
    "spearman_within_channel",
    "pairwise_accuracy",
    "band_f1",
]
CHANNELS_PATH = config.ROOT_DIR / "configs" / "channels.yaml"
# `demo.to_inputs` corta os títulos neste tamanho.
TITLE_CHARS = 60

# O título pode conter "|", então as colunas são ancoradas pelo fim da linha.
ROW = re.compile(
    r"^\| (?P<rank>\d+)\. (?P<title>.*) \| (?P<predicted>[\d,]+) \| "
    r"(?P<low>[\d,]+)–(?P<high>[\d,]+) \| (?P<real>[\d,]+) \| "
    r"(?P<flag>sim|não) \| (?P<blocks>[^|]*) \|$"
)
PAIRS = re.compile(r"^Pares na ordem certa: (\d+) de (\d+)\.$")


def _number(text: str) -> int:
    return int(text.replace(",", ""))


def parse(report: str, sectors: dict[str, dict]) -> list[dict]:
    """Canais do relatório, cada um com os seus Shorts na ordem prevista."""
    channels = []
    for line in report.splitlines():
        if line.startswith("## ") and line[3:] in sectors:
            info = sectors[line[3:]]
            channels.append(
                {
                    "id": info["handle"].lstrip("@"),
                    "name": info["name"],
                    "sector": info["sector"],
                    "kind": info["kind"],
                    "pairs_right": 0,
                    "pairs_total": 0,
                    "shorts": [],
                }
            )
        elif channels and (row := ROW.match(line)):
            title = row["title"].strip()
            # Um espaço na posição do corte some na leitura da tabela.
            cut = len(row["title"]) >= TITLE_CHARS - 1
            channels[-1]["shorts"].append(
                {
                    "id": row["rank"],
                    "title": f"{title}…" if cut else title,
                    "predicted": _number(row["predicted"]),
                    "low": _number(row["low"]),
                    "high": _number(row["high"]),
                    "real": _number(row["real"]),
                    "low_confidence": row["flag"] == "sim",
                    "blocks": row["blocks"].strip().split(", "),
                }
            )
        elif channels and (pairs := PAIRS.match(line)):
            channels[-1]["pairs_right"] = int(pairs[1])
            channels[-1]["pairs_total"] = int(pairs[2])
    return channels


def build() -> str:
    """Conteúdo de `recorded.json`."""
    listed = yaml.safe_load(CHANNELS_PATH.read_text())["holdout_channels"]
    channels = parse(REPORT_PATH.read_text(), {c["name"]: c for c in listed})
    return json.dumps({"channels": channels}, ensure_ascii=False, indent=2) + "\n"


def _experiments(name: str) -> list[dict]:
    """Linhas de um experimento, com nulo no lugar das métricas sem valor."""
    table = pd.read_csv(REPORTS_DIR / name).set_index("experimento")
    return [
        {"id": experiment}
        | {
            metric: None if pd.isna(value) else round(value, 6)
            for metric, value in row.items()
        }
        for experiment, row in table[RESULT_COLUMNS].iterrows()
    ]


def build_results() -> str:
    """Conteúdo de `results.json`."""
    text = pd.read_csv(REPORTS_DIR / "metadata_text_results.csv")
    text = text.set_index("experimento")["coverage"]
    confidence = pd.read_csv(REPORTS_DIR / "confidence_results.csv")
    confidence = confidence.set_index("analise")["cobertura_teste_folga_por_grupo"]
    results = {
        "blocks": _experiments("multimodal_results.csv"),
        "llm": _experiments("llm_baseline_results.csv"),
        "coverage": {
            "test": round(confidence["intervalo_grupo_desatualizado_ou_queda"], 6),
            "unseen_channels": round(
                text["lgbm_todos_intervalo_canais_nao_vistos_com_folga"], 6
            ),
        },
    }
    return json.dumps(results, ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(build())
    RESULTS_PATH.write_text(build_results())
    print(f"Dados da tela gravados em {DATA_DIR}")


if __name__ == "__main__":
    main()

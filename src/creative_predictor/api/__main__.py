"""Sobe a API e, se já foi compilada, a tela: `python -m creative_predictor.api`.

Uso:
    uv run --extra web python -m creative_predictor.api [--port 8000]
"""

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # Só na própria máquina: a API não tem login e lê a base local.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("creative_predictor.api.main:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()

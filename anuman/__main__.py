import argparse
from pathlib import Path

from .checks import BadData


def main() -> int:
    parser = argparse.ArgumentParser(prog="anuman")
    parser.add_argument("command", choices=["daily", "serve"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(args.root), host=args.host, port=args.port)
        return 0

    from .pipeline import Pipeline

    try:
        state = Pipeline(args.root).daily()
    except BadData as problem:
        print(f"No forecast today. {problem}")
        return 1
    print(f"model {state['forecast']['model']}, live {state['live']['ours']}")
    print(f"backtest {state['backtest']['scores']}")
    print(f"against the operator {state['backtest']['against_operator']}")
    print(f"warnings {state['checks']['warnings']}, input shift {state['checks']['shift']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

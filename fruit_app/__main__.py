import argparse
from pathlib import Path

from waitress import serve

from .detection import ROOT, Config, Detector, ModelError
from .web import create_app


def main():
    parser = argparse.ArgumentParser(description="Сервер распознавания фруктов")
    parser.add_argument("--config", type=Path, default=ROOT / "detector.json")
    parser.add_argument("--demo", action="store_true", help="Проверка с весами COCO")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--https-cookie", action="store_true", help="Для сервера за HTTPS-прокси")
    args = parser.parse_args()
    detector = Detector(Config.read(args.config, args.demo), args.demo)
    try:
        detector.prepare()
    except ModelError as exc:
        parser.exit(2, f"{exc}\n")
    app = create_app(detector, args.database, secure_cookie=args.https_cookie)
    print(f"Сервер слушает http://{args.host}:{args.port}", flush=True)
    serve(app, host=args.host, port=args.port, threads=4, max_request_body_size=20 * 1024 * 1024)


if __name__ == "__main__":
    main()

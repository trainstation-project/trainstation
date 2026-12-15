from argparse import ArgumentParser

from trainstation.model_conversion import export_to_huggingface, import_from_huggingface


def main() -> None:
    parser = ArgumentParser(description="converts models between HF and trainstation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser("import", help="HF model (directory or hub repo) to a trainstation model")
    import_parser.add_argument("load_path", type=str)
    import_parser.add_argument("save_path", type=str)

    export_parser = subparsers.add_parser("export", help="trainstation model to a HF model")
    export_parser.add_argument("load_path", type=str)
    export_parser.add_argument("save_path", type=str)
    export_parser.add_argument("--model-type", type=str, required=True, help="HF model type, like llama or granite")

    args = parser.parse_args()

    if args.command == "import":
        import_from_huggingface(args.load_path, args.save_path)
    else:
        export_to_huggingface(args.load_path, args.model_type, args.save_path)


if __name__ == "__main__":
    main()

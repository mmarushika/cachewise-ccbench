def discover_jsonl_files(input_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(input_dir.glob("*.jsonl")):
        files.append(path)
    return files 

def main() -> None:
    input_dir = "/workspace/cachewise-coding-traces/raw_traces"
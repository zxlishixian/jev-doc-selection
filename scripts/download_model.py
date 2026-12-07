"""Download a model to a local directory: hf-mirror first, ModelScope if that fails (e.g. 429 rate limit).

    ~/venvs/jev/bin/python scripts/download_model.py Qwen/Qwen3-8B ~/models/Qwen3-8B
    ~/venvs/jev/bin/python scripts/download_model.py BAAI/bge-reranker-v2-m3 ~/models/bge-reranker-v2-m3

ModelScope needs `pip install modelscope`. Reruns skip files that are already complete.
"""

import os
import sys


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    repo, dest = sys.argv[1], os.path.expanduser(sys.argv[2])
    os.makedirs(dest, exist_ok=True)
    try:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from huggingface_hub import snapshot_download
        print("hf-mirror:", snapshot_download(repo, local_dir=dest), flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"hf-mirror failed ({type(e).__name__}: {str(e)[:200]}); trying ModelScope", flush=True)
        try:
            from modelscope import snapshot_download as ms_download
        except ImportError:
            raise SystemExit("modelscope is not installed: ~/venvs/jev/bin/pip install modelscope, then rerun")
        print("ModelScope:", ms_download(repo, local_dir=dest), flush=True)
    files = sorted(os.listdir(dest))
    size = sum(os.path.getsize(os.path.join(dest, f)) for f in files if os.path.isfile(os.path.join(dest, f)))
    print(f"{dest}: {len(files)} files, {size / 1e9:.2f} GB; config.json {'ok' if 'config.json' in files else 'MISSING'}")


if __name__ == "__main__":
    main()

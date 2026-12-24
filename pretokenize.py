import argparse
import os
from functools import partial

import ray
import ray.data

from llm.configs.gpt_config import DEFAULT_GPT_CONFIG
from llm.pretrain.dataset import pack_tokenize_batch

DEFAULT_INPUT_PATH = "./data/en-parquet"
DEFAULT_OUTPUT_PATH = "./data/en-parquet-tokenized"

SPLIT_DIRS = {
    "train": "is_train=1",
    "val": "is_train=0",
}


def pretokenize_split(
    input_dir: str,
    output_dir: str,
    context_length: int,
    batch_size: int,
    num_tasks: int,
    pack_documents: bool = True,
    limit_files: int | None = None,
) -> None:
    """Pre-tokenize a Parquet split into 1-to-1 fixed-length (input_ids, labels) Parquet files."""
    if limit_files is not None:
        parquet_files = sorted(
            os.path.join(input_dir, f)
            for f in os.listdir(input_dir)
            if f.endswith(".parquet")
        )[:limit_files]
        if not parquet_files:
            raise FileNotFoundError(f"No .parquet files found in {input_dir}")
        source: str | list[str] = parquet_files
    else:
        source = input_dir

    os.makedirs(output_dir, exist_ok=True)

    fn = partial(
        pack_tokenize_batch,
        context_length=context_length,
        pack_documents=pack_documents,
    )

    ds = (
        ray.data.read_parquet(source)
        .select_columns(["text"])
        .map_batches(
            fn,
            batch_size=batch_size,
            batch_format="numpy",
            zero_copy_batch=True,
            compute=ray.data.TaskPoolStrategy(size=num_tasks),
        )
    )

    ds.write_parquet(output_dir)


def main(
    input_path: str,
    output_path: str,
    splits: list[str],
    context_length: int,
    batch_size: int,
    num_tasks: int,
    pack_documents: bool,
    limit_files: int | None,
) -> None:
    ray.init(
        ignore_reinit_error=True,
        runtime_env={
            "py_modules": ["."],
            "excludes": ["models", "gpt2", ".git", ".venv", "data", ".ruff_cache", "*.db"],
        },
    )

    try:
        for split in splits:
            split_subdir = SPLIT_DIRS[split]
            in_dir = os.path.join(input_path, split_subdir)
            out_dir = os.path.join(output_path, split_subdir)
            print(f"Pre-tokenizing split '{split}': {in_dir} -> {out_dir}")
            pretokenize_split(
                input_dir=in_dir,
                output_dir=out_dir,
                context_length=context_length,
                batch_size=batch_size,
                num_tasks=num_tasks,
                pack_documents=pack_documents,
                limit_files=limit_files,
            )
            print(f"Finished split '{split}' -> {out_dir}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Offline Ray Data pre-tokenization job that converts raw text Parquet splits "
            "into fixed-length (input_ids, labels) Parquet rows for Ray 2.61 mid-epoch checkpointing."
        )
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=DEFAULT_INPUT_PATH,
        help="Input directory containing is_train=1 and is_train=0 Parquet folders.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="Output directory where pre-tokenized is_train=1 and is_train=0 Parquet folders are written.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=list(SPLIT_DIRS.keys()),
        default=["train", "val"],
        help="Dataset splits to pre-tokenize.",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=DEFAULT_GPT_CONFIG["context_length"],
        help="Sequence length for each (input_ids, labels) row.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Number of raw documents per tokenization batch.",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=6,
        help="Maximum concurrent Ray Data tokenization tasks.",
    )
    parser.add_argument(
        "--no-pack-documents",
        action="store_true",
        help="Tokenize each document independently instead of packing across document boundaries.",
    )
    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="Optional cap on input Parquet files per split (useful for smoke tests).",
    )
    args = parser.parse_args()

    main(
        input_path=os.path.abspath(args.input_path),
        output_path=os.path.abspath(args.output_path),
        splits=args.splits,
        context_length=args.context_length,
        batch_size=args.batch_size,
        num_tasks=args.num_tasks,
        pack_documents=not args.no_pack_documents,
        limit_files=args.limit_files,
    )

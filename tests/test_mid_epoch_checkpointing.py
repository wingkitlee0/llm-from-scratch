import json
import os
import shutil
import tempfile
import unittest
from contextlib import nullcontext
from typing import Any

import lightning as L
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import ray
import ray.data
import ray.train
import torch
from ray.train import (
    DataConfig,
    DatasetCheckpointConfig,
    FailureConfig,
    RunConfig,
    ScalingConfig,
)
from ray.train.lightning import RayDDPStrategy, RayLightningEnvironment, prepare_trainer
from ray.train.torch import TorchTrainer

from llm.pretrain.callbacks import CustomRayTrainReportCallback, IntervalConfig
from llm.pretrain.dataset import pack_tokenize_batch
from llm.pretrain.module import GPTLightningModule
from pretokenize import pretokenize_split


def _tiny_gpt_config(context_length: int = 64) -> dict[str, Any]:
    return {
        "vocab_size": 50257,
        "context_length": context_length,
        "emb_dim": 64,
        "n_heads": 2,
        "n_layers": 2,
        "drop_rate": 0.0,
        "dropout_rate": 0.0,
        "qkv_bias": False,
    }


class _CrashAndLogCallback(L.Callback):
    def __init__(self, log_path: str, attempt: str, crash_at_batch: int | None) -> None:
        super().__init__()
        self.log_path = log_path
        self.attempt = attempt
        self.crash_at_batch = crash_at_batch

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        first_tokens = [
            tuple(int(t) for t in row.detach().cpu().tolist())
            for row in batch["input_ids"]
        ]
        with open(self.log_path, "a") as f:
            f.write(
                json.dumps(
                    {
                        "attempt": self.attempt,
                        "batch_idx": int(batch_idx),
                        "global_step": int(trainer.global_step),
                        "n_rows": int(batch["input_ids"].shape[0]),
                        "fingerprints": first_tokens,
                    }
                )
                + "\n"
            )
        if self.crash_at_batch is not None and batch_idx == self.crash_at_batch:
            raise RuntimeError(f"Simulated mid-epoch crash at batch {batch_idx}")


class TestMidEpochCheckpointing(unittest.TestCase):
    def test_pack_tokenize_batch(self) -> None:
        texts = np.array(
            [f"Document {i}: " + ("hello world token stream " * 25) for i in range(10)],
            dtype=object,
        )
        packed = pack_tokenize_batch({"text": texts}, context_length=64, pack_documents=True)
        self.assertGreater(len(packed["input_ids"]), 0)
        self.assertEqual(packed["input_ids"].shape, packed["labels"].shape)
        self.assertEqual(packed["input_ids"].shape[1], 64)
        # Labels are shifted by +1 relative to input_ids
        np.testing.assert_array_equal(packed["input_ids"][:, 1:], packed["labels"][:, :-1])

        unpacked = pack_tokenize_batch({"text": texts}, context_length=64, pack_documents=False)
        self.assertGreater(len(unpacked["input_ids"]), 0)
        self.assertLessEqual(len(unpacked["input_ids"]), len(packed["input_ids"]))

        empty = pack_tokenize_batch({"text": np.array(["tiny"], dtype=object)}, context_length=64)
        self.assertEqual(empty["input_ids"].shape, (0, 64))
        self.assertEqual(empty["labels"].shape, (0, 64))

    def test_pretokenize_and_ray_261_mid_epoch_resume(self) -> None:
        tmpdir = tempfile.mkdtemp(prefix="test_ray_261_ckpt_")
        raw_dir = os.path.join(tmpdir, "raw")
        pretok_dir = os.path.join(tmpdir, "pretok")
        storage_path = os.path.join(tmpdir, "storage")
        log_path = os.path.join(tmpdir, "seen.jsonl")
        os.makedirs(raw_dir, exist_ok=True)

        try:
            # Create 2 raw Parquet files with distinct documents so every chunk is unique
            for part in range(2):
                docs = [
                    f"part{part}_doc{i}_seed{part * 1000 + i} "
                    + " ".join(f"w{part}_{i}_{k}" for k in range(30))
                    for i in range(12)
                ]
                pq.write_table(
                    pa.table({"text": pa.array(docs, type=pa.string())}),
                    os.path.join(raw_dir, f"raw_{part:02d}.parquet"),
                )

            tests_dir = os.path.abspath(os.path.dirname(__file__))
            repo_root = os.path.abspath(os.path.join(tests_dir, ".."))
            src_dir = os.path.join(repo_root, "src")
            ray.init(
                ignore_reinit_error=True,
                runtime_env={
                    "env_vars": {
                        "PYTHONPATH": os.pathsep.join([src_dir, repo_root, tests_dir])
                    }
                },
            )
            try:
                pretokenize_split(
                    input_dir=raw_dir,
                    output_dir=pretok_dir,
                    context_length=64,
                    batch_size=10,
                    num_tasks=2,
                    pack_documents=True,
                )

                total_rows = ray.data.read_parquet(pretok_dir).count()
                self.assertGreaterEqual(total_rows, 40)

                def train_func(config: dict[str, Any]) -> None:
                    checkpoint = ray.train.get_checkpoint()
                    resumed = checkpoint is not None
                    ckpt_ctx = (
                        checkpoint.as_directory()
                        if checkpoint is not None
                        else nullcontext(None)
                    )
                    with ckpt_ctx as ckpt_dir:
                        data_state = None
                        ckpt_path = None
                        if ckpt_dir is not None:
                            ckpt_path = os.path.join(
                                ckpt_dir, CustomRayTrainReportCallback.CHECKPOINT_NAME
                            )
                            data_state_path = os.path.join(
                                ckpt_dir, CustomRayTrainReportCallback.DATA_STATE_NAME
                            )
                            assert os.path.exists(data_state_path), "data_state.json missing!"
                            with open(data_state_path) as f:
                                data_state = json.load(f)

                        train_data = ray.train.get_dataset_shard("train", state_dict=data_state)
                        assert train_data is not None

                        train_loader = train_data.iter_torch_batches(
                            batch_size=4,
                            dtypes={"input_ids": torch.long, "labels": torch.long},
                            drop_last=False,
                            prefetch_batches=0,
                            local_shuffle_buffer_size=16,
                        )

                        model = GPTLightningModule.create(_tiny_gpt_config(64))
                        trainer = L.Trainer(
                            strategy=RayDDPStrategy(),
                            max_epochs=1,
                            accelerator="cpu",
                            devices=1,
                            plugins=RayLightningEnvironment(),
                            callbacks=[
                                _CrashAndLogCallback(
                                    log_path=log_path,
                                    attempt="resume" if resumed else "initial",
                                    crash_at_batch=None if resumed else 6,
                                ),
                                CustomRayTrainReportCallback(
                                    interval=IntervalConfig(
                                        every_n_batches=4, every_n_epochs=None
                                    ),
                                    train_data_iterator=train_data,
                                ),
                            ],
                            accumulate_grad_batches=2,
                            enable_progress_bar=False,
                            enable_checkpointing=False,
                            logger=False,
                        )
                        trainer = prepare_trainer(trainer)
                        trainer.fit(model, train_dataloaders=train_loader, ckpt_path=ckpt_path)

                train_ds = ray.data.read_parquet(pretok_dir, shuffle="files")
                trainer = TorchTrainer(
                    train_func,
                    datasets={"train": train_ds},
                    dataset_config=DataConfig(
                        dataset_checkpoint_configs={
                            "train": DatasetCheckpointConfig(
                                id_column="_row_id",
                                generate_id_column=True,
                            )
                        }
                    ),
                    scaling_config=ScalingConfig(num_workers=1, use_gpu=False),
                    run_config=RunConfig(
                        storage_path=storage_path,
                        name="test_mid_epoch_resume",
                        failure_config=FailureConfig(max_failures=1),
                    ),
                )
                trainer.fit()
            finally:
                ray.shutdown()

            with open(log_path) as f:
                records = [json.loads(line) for line in f]
            initial = [r for r in records if r["attempt"] == "initial"]
            resumed = [r for r in records if r["attempt"] == "resume"]

            self.assertGreater(len(initial), 0)
            self.assertGreater(len(resumed), 0)

            # IntervalConfig fires at batch_idx == 4 (batches 0..4 committed)
            committed = [r for r in initial if r["batch_idx"] <= 4]
            committed_rows = sum(r["n_rows"] for r in committed)
            resumed_rows = sum(r["n_rows"] for r in resumed)

            # Verify zero overlap between committed rows and resumed rows
            committed_fps = {tuple(fp) for r in committed for fp in r["fingerprints"]}
            resumed_fps = {tuple(fp) for r in resumed for fp in r["fingerprints"]}
            self.assertEqual(len(committed_fps & resumed_fps), 0)

            # Lightning's _DataFetcher peeks 1 batch (4 rows) ahead before on_train_batch_end
            self.assertIn(total_rows - (committed_rows + resumed_rows), (0, 4))

            # Global step continues monotonically from checkpoint
            self.assertGreaterEqual(resumed[0]["global_step"], committed[-1]["global_step"])
            self.assertGreater(resumed[-1]["global_step"], committed[-1]["global_step"])
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

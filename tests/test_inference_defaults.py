# Copyright 2026 Molence Bio
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prediction runs without MC dropout or TF32 and one diffusion sample at a
time; evaluation during training keeps its own settings."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from click.testing import CliRunner

from mol.config.base import configs as configs_base
from mol.config.inference import inference_configs
from mol.config.parser import parse_configs
from mol.runner import batch_inference
from mol.runner.inference import InferenceRunner
from mol.model.triangular.layers import _strict_checkpoint_init, trunc_normal_init_


def parsed(configs):
    return parse_configs(configs=configs, fill_required_with_null=True)


class InferenceDefaultsTest(unittest.TestCase):
    def test_truncated_initialization_scope(self):
        # Stop during construction so this check needs neither model data nor a GPU.
        for strict in (True, False):
            def check_scope(runner):
                self.assertEqual(_strict_checkpoint_init.get(), strict)
                raise RuntimeError("stop after scope check")

            with self.subTest(strict=strict), patch.object(InferenceRunner, "init_env"), \
                    patch.object(InferenceRunner, "init_basics"), \
                    patch.object(InferenceRunner, "init_model", check_scope):
                with self.assertRaisesRegex(RuntimeError, "stop after scope check"):
                    InferenceRunner(SimpleNamespace(load_strict=strict))
                self.assertFalse(_strict_checkpoint_init.get())

    def test_strict_checkpoint_init_preserves_random_stream(self):
        state = np.random.get_state()
        try:
            weight = torch.full((13, 7), 42.0)
            trunc_normal_init_(weight)
            expected = np.random.random(5)
            np.random.set_state(state)
            weight.fill_(42.0)
            token = _strict_checkpoint_init.set(True)
            try:
                trunc_normal_init_(weight)
            finally:
                _strict_checkpoint_init.reset(token)
            self.assertTrue(torch.all(weight == 42.0))
            np.testing.assert_array_equal(expected, np.random.random(5))
        finally:
            np.random.set_state(state)

    def test_prediction_defaults(self):
        configs = parsed({**configs_base, **inference_configs})
        self.assertEqual(configs.mc_dropout_apply_rate, 0.0)
        self.assertEqual(configs.mc_dropout_rate, 0.0)
        self.assertFalse(configs.enable_tf32)
        self.assertEqual(configs.infer_setting.sample_diffusion_chunk_size, 1)
        # The rest of infer_setting is the shared one.
        self.assertEqual(
            configs.infer_setting.chunk_size,
            configs_base["infer_setting"]["chunk_size"].value,
        )

    def test_mol_pred_leaves_tf32_off(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.json").write_text("[]")
            with patch.object(batch_inference, "inference_jsons") as run:
                result = CliRunner().invoke(
                    batch_inference.mol_cli, ["pred", "-i", str(Path(d) / "a.json"), "-o", d]
                )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertFalse(run.call_args.kwargs["enable_tf32"])

    def test_training_evaluation_is_unchanged(self):
        configs = parsed(dict(configs_base))
        self.assertEqual(configs.mc_dropout_apply_rate, 0.4)
        self.assertEqual(configs.infer_setting.sample_diffusion_chunk_size, 5)


if __name__ == "__main__":
    unittest.main()

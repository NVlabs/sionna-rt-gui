#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import numpy as np

from sionna_rt_gui.config import GuiConfig
from sionna_rt_gui.sionna_utils import (
    get_built_in_scenes,
    prepare_and_normalize_cir,
    prepare_and_normalize_cir_batch,
)


def test_get_built_in_scenes():
    scenes = get_built_in_scenes()
    assert len(scenes) > 0
    assert "etoile" in scenes

    cfg = GuiConfig(config_path="__memory__")
    assert cfg.default_scene_filename in scenes


def test_cir_fallback_per_link_and_symbol():
    taps = np.zeros((2, 1, 1, 1, 14, 48), dtype=np.complex64)
    taps[1, 0, 0, 0, 0, 3] = 1e-12j
    taps[1, 0, 0, 0, 1, :2] = [1, -1]
    original = taps.copy()
    batch = prepare_and_normalize_cir_batch(
        taps, np.arange(1), np.arange(2), 2, 20e6, 0, 1
    )
    expected = np.full((2, 1, 14), 1e-10)
    expected[1, 0, :2] = [1e-12, np.sqrt(2)]
    np.testing.assert_allclose(batch["taps_norm"], expected)
    empty = ~np.any(original[:, 0, :, 0], axis=-1)
    np.testing.assert_array_equal(batch["tap_indices"][empty, 0], 0)
    np.testing.assert_array_equal(batch["taps"][empty, 0], 1)
    np.testing.assert_array_equal(batch["taps"][empty, 1:], 0)

    for rx in range(2):
        live = prepare_and_normalize_cir(taps, 0, rx, 2, 0, 1)
        np.testing.assert_allclose(live["norms"], expected[rx, 0])
        for key in ("taps", "tap_indices"):
            np.testing.assert_array_equal(live[key], batch[key][rx, 0].ravel())
    np.testing.assert_array_equal(taps, original)

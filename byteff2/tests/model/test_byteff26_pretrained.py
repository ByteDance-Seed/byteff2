# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numerical regression tests for the released ByteFF-26 weights."""

import pytest
import torch
import yaml

from byteff2.data import GraphData
from byteff2.train import load_pretrained_model
from byteff2.utils import get_asset_path


_SMILES = {
    "methanol": "[C:1]([O:2][H:6])([H:3])([H:4])[H:5]",
    "ethanol": "[C:1]([C:2]([O:3][H:9])([H:7])[H:8])([H:4])([H:5])[H:6]",
}
# Captured on CPU/float32 for the v1.1.1 released ByteFF-26 weights.
# Bond lengths/sigma: Angstrom; charges: e; epsilon/proper coefficients: kcal/mol.
_EXPECTED = {
    "member_01": {
        "methanol": {
            "PreMMBonded.bond_r0": [1.431919, 1.097383, 1.097383, 1.097383, 0.971364],
            "PreLJEs.charges": [0.105853, -0.611434, 0.034473, 0.034473, 0.034473, 0.402161],
            "PreLJEs.sigma": [3.396746, 3.244919, 2.425184, 2.425184, 2.425184, 0.542110],
            "PreLJEs.epsilon": [0.106995, 0.095346, 0.020590, 0.020590, 0.020590, 0.005119],
            "proper_first": [1.929145, -0.749596, 0.095159, 0.153174],
        },
        "ethanol": {
            "PreMMBonded.bond_r0": [1.536329, 1.097260, 1.097260, 1.097260, 1.439753, 1.099055, 1.099055, 0.971392],
            "PreLJEs.charges": [
                -0.127107,
                0.124588,
                -0.606166,
                0.044346,
                0.044346,
                0.044346,
                0.038939,
                0.038939,
                0.397768,
            ],
            "PreLJEs.sigma": [3.397558, 3.397285, 3.242659, 2.599934, 2.599934, 2.599934, 2.422405, 2.422405, 0.538036],
            "PreLJEs.epsilon": [
                0.107328,
                0.107283,
                0.095097,
                0.020668,
                0.020668,
                0.020668,
                0.021156,
                0.021156,
                0.005033,
            ],
            "proper_first": [2.405554, -0.650123, 0.187666, 0.218554],
        },
    },
    "ensemble": {
        "methanol": {
            "PreMMBonded.bond_r0": [1.428461, 1.097158, 1.097158, 1.097158, 0.970565],
            "PreLJEs.charges": [0.104935, -0.607214, 0.033681, 0.033681, 0.033681, 0.401236],
            "PreLJEs.sigma": [3.397835, 3.241843, 2.423484, 2.423484, 2.423484, 0.541143],
            "PreLJEs.epsilon": [0.107132, 0.093728, 0.020546, 0.020546, 0.020546, 0.004754],
            "proper_first": [1.750962, -0.692003, 0.148703, 0.104938],
        },
        "ethanol": {
            "PreMMBonded.bond_r0": [1.537526, 1.096701, 1.096701, 1.096701, 1.437013, 1.098638, 1.098638, 0.970672],
            "PreLJEs.charges": [
                -0.124188,
                0.121165,
                -0.600758,
                0.044030,
                0.044030,
                0.044030,
                0.036689,
                0.036689,
                0.398314,
            ],
            "PreLJEs.sigma": [3.396320, 3.397170, 3.242212, 2.599923, 2.599923, 2.599923, 2.423356, 2.423356, 0.538869],
            "PreLJEs.epsilon": [
                0.107730,
                0.107613,
                0.094367,
                0.020782,
                0.020782,
                0.020782,
                0.020926,
                0.020926,
                0.004727,
            ],
            "proper_first": [2.295554, -0.609778, 0.203252, 0.164918],
        },
    },
}
# Allow ordinary floating-point variation without accepting wrong weights/units.
_ATOL = {
    "PreMMBonded.bond_r0": 0.002,
    "PreLJEs.charges": 0.0005,
    "PreLJEs.sigma": 0.005,
    "PreLJEs.epsilon": 0.0005,
    "proper_first": 0.005,
}


@pytest.fixture(scope="module")
def models():
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield {
            "member_01": load_pretrained_model("ByteFF-26", member=1, device="cpu"),
            "ensemble": load_pretrained_model("ByteFF-26", device="cpu"),
        }
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.mark.parametrize("model_name", ["member_01", "ensemble"])
@pytest.mark.parametrize("molecule_name", ["methanol", "ethanol"])
def test_pretrained_byteff26_parameters(models, model_name, molecule_name):
    model = models[model_name]
    if model_name == "ensemble":
        assert len(model.models) == 5
    data = GraphData(molecule_name, _SMILES[molecule_name])
    with torch.no_grad():
        parameters = model(data, skip_ff=True, do_patch=False)["ff_parameters"]
    for key, values in _EXPECTED[model_name][molecule_name].items():
        actual = parameters["PreMMBonded.proper_k"][0] if key == "proper_first" else parameters[key].flatten()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, actual.new_tensor(values), rtol=0.002, atol=_ATOL[key])
    assert abs(parameters["PreLJEs.charges"].sum().item()) < 1e-4


def test_pretrained_byteff26_member_energy_and_forces(models):
    # Fixed coordinates avoid RDKit conformer-generation/version variability.
    coords = torch.tensor(
        [[0, 0, 0], [1.43, 0, 0], [-0.36, 1.03, 0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89], [1.75, 0.9, 0]],
        dtype=torch.float32,
    ).numpy()
    data = GraphData("methanol", _SMILES["methanol"], confdata={"coords": coords[None]}, max_n_confs=1)
    with torch.no_grad():
        predictions = models["member_01"](data, do_patch=False)
    # kcal/mol and kcal/mol/Angstrom; tolerances intentionally not bitwise strict.
    torch.testing.assert_close(predictions["energy"], torch.tensor([[9.594728]]), rtol=0.002, atol=0.05)
    expected_forces = torch.tensor(
        [
            [11.312495, 6.182935, 0.000011],
            [-0.847044, -21.453436, -0.000011],
            [-4.292017, 3.826274, 0.000000],
            [-5.000079, -3.827442, 5.672359],
            [-5.000068, -3.827446, -5.672362],
            [3.826713, 19.099115, 0.000003],
        ]
    )
    torch.testing.assert_close(predictions["forces"][:, 0], expected_forces, rtol=0.002, atol=0.1)


def test_release_configs_only_contain_inference_model():
    paths = [f"ByteFF-26/models/member-{i:02d}" for i in range(1, 6)] + ["ByteFF-Pol-25/model"]
    for path in paths:
        with open(get_asset_path(f"{path}/fftrainer_config_in_use.yaml")) as file:
            config = yaml.safe_load(file)
        assert set(config) == {"model"}, path
        assert "check_point" not in config["model"], path

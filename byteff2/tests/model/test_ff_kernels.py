# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from byteff2.model.ff_layers.ff_kernels import ClassicalForceField
from byteff2.utils.definitions import MMParam


def test_improper_energy_and_forces_match_symmetric_three_term_potential():
    """One predicted k represents the three cyclic impropers with k/3 each."""
    coords = torch.tensor(
        [
            [[0.1, -0.2, 0.35]],
            [[1.1, 0.2, -0.1]],
            [[-0.2, 1.3, 0.2]],
            [[-0.8, -0.7, 0.4]],
        ],
        dtype=torch.float64,
    )
    params = {MMParam.improper_k: torch.tensor([[7.3]], dtype=torch.float64)}
    expected_energy = torch.tensor([[4.524654105749409]], dtype=torch.float64)
    expected_forces = torch.tensor(
        [
            [[-9.174946713093032, 14.251431981346437, -10.742821945462891]],
            [[4.306581651762329, -6.778437342169169, 3.3703669183806118]],
            [[0.3978171270076967, 0.22804425160767153, 2.484559483942311]],
            [[4.4705479343230055, -7.7010388907849405, 4.887895543139969]],
        ],
        dtype=torch.float64,
    )

    # These reference values come from an independent OpenMM
    # PeriodicTorsionForce containing the same three rows emitted to ITP.
    for improper_idx in (
        [[0, 1, 2, 3]],
        [[0, 2, 3, 1]],
        [[0, 3, 1, 2]],
    ):
        energy, forces, _ = ClassicalForceField.calc_improper(
            coords,
            params,
            torch.tensor(improper_idx),
            torch.tensor([1]),
        )
        torch.testing.assert_close(energy, expected_energy, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(forces, expected_forces, rtol=1e-12, atol=1e-12)


def test_improper_partial_hessian_is_permutation_symmetric():
    coords = torch.tensor(
        [
            [[0.1, -0.2, 0.35]],
            [[1.1, 0.2, -0.1]],
            [[-0.2, 1.3, 0.2]],
            [[-0.8, -0.7, 0.4]],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    params = {MMParam.improper_k: torch.tensor([[7.3]], dtype=torch.float64)}
    expected_hessian = None

    for improper_idx in (
        [[0, 1, 2, 3]],
        [[0, 2, 3, 1]],
        [[0, 3, 1, 2]],
    ):
        _, _, hessian = ClassicalForceField.calc_improper(
            coords,
            params,
            torch.tensor(improper_idx),
            torch.tensor([1]),
            calc_partial_hessian=True,
        )
        assert hessian.shape == (1, 1, 16, 9)
        # Partial Hessians use the local atom order from improper_idx. Map
        # both local axes back to absolute atom order before comparing.
        absolute_order = torch.argsort(torch.tensor(improper_idx[0]))
        hessian = hessian.reshape(1, 1, 4, 4, 9)
        hessian = hessian.index_select(2, absolute_order).index_select(3, absolute_order)
        if expected_hessian is None:
            expected_hessian = hessian
        else:
            torch.testing.assert_close(hessian, expected_hessian, rtol=1e-12, atol=1e-12)

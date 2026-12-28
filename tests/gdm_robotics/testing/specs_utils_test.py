# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for explicit values in the random spec helpers."""

from unittest import mock

import dm_env
from gdm_robotics.testing import specs_utils


def test_empty_timestep_keeps_first():
  with mock.patch.object(
      specs_utils, "random_step_type", return_value=dm_env.StepType.LAST
  ):
    assert specs_utils.empty_timestep(dm_env.StepType.FIRST).first()
    assert specs_utils.empty_timestep().last()


def test_explicit_empty_values_and_scalar_shapes():
  assert specs_utils.random_string(length=0) == ""
  assert specs_utils.random_shape(ndims=0) == ()
  for make_spec in (specs_utils.unit_array_spec, specs_utils.random_array_spec):
    spec = make_spec(shape=(), name="")
    assert spec.shape == ()
    assert spec.name == ""

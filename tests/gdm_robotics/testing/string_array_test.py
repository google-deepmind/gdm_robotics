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
"""Check generated string observations against dm_env specs."""

from dm_env import specs
from gdm_robotics.testing import specs_utils
import pytest


@pytest.mark.parametrize("shape", [(), (0,), (2,), (2, 3)])
@pytest.mark.parametrize("string_type", [str, bytes])
def test_generated_strings_match_spec(shape, string_type):
  spec = specs.StringArray(shape=shape, string_type=string_type)
  value = specs_utils.valid_primitive_value(spec)
  spec.validate(value)
  assert value.shape == shape
  assert all(len(element) >= 5 for element in value.flat)

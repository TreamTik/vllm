# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

pytestmark = pytest.mark.skip_global_cleanup


def test_runtime_rejection_hook_raises_for_tree_mode():
    proposer = object.__new__(SpecDecodeBaseProposer)
    proposer.speculative_config = SimpleNamespace(
        use_speculative_token_tree=lambda: True,
        method="eagle",
    )

    with pytest.raises(NotImplementedError, match="speculative_token_tree"):
        SpecDecodeBaseProposer._raise_if_speculative_token_tree_unimplemented(
            proposer
        )


def test_runtime_rejection_hook_is_noop_without_tree_mode():
    proposer = object.__new__(SpecDecodeBaseProposer)
    proposer.speculative_config = SimpleNamespace(
        use_speculative_token_tree=lambda: False,
        method="eagle",
    )

    SpecDecodeBaseProposer._raise_if_speculative_token_tree_unimplemented(proposer)

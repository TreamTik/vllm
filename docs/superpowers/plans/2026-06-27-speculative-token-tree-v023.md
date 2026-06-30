# Speculative Token Tree v023 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `speculative_token_tree` to upstream v023 `SpeculativeConfig` as a supported `--speculative-config` subfield for `eagle`, `eagle3`, `mtp`, and `dflash`, validate it, thread it through the public speculative decode path, and fail explicitly until tree execution backends exist.

**Architecture:** Keep the external interface narrow by adding the field only to `SpeculativeConfig` and reusing the existing `--speculative-config` JSON path. Centralize parsing, normalization, method gating, and `num_speculative_tokens` inference in `SpeculativeConfig`, then make the proposer base class reject runtime tree execution uniformly so downstream backends can later override one hook instead of reworking the config layer.

**Tech Stack:** Python 3.11, Pydantic dataclass config system, pytest, vLLM v1 speculative decoding stack, Markdown docs

## Global Constraints

- Work only in `/root/worktrees/vllm-spec-tree-v023` on branch `feat/speculative-token-tree-v023`.
- Support `speculative_token_tree` only when `method` is `eagle`, `eagle3`, `mtp`, or `dflash`.
- Accept `speculative_token_tree` only as a `--speculative-config` subfield; do not add a top-level `--speculative-token-tree` flag.
- Do not implement generic CUDA, CPU, or Ascend tree execution in this phase.
- Tree requests on unimplemented runtimes must raise explicit errors; never silently ignore or downgrade them.
- Add automated tests for config contract, CLI parsing, and runtime rejection.
- In this environment, prepend `TORCH_DEVICE_BACKEND_AUTOLOAD=0` to Python and pytest commands to avoid `torch_npu` auto-load failures.

---

## File Map

- Modify: `vllm/config/speculative.py`
  - Add the new field, normalization helpers, method gating, `num_speculative_tokens` inference, and hash participation.
- Modify: `tests/test_config.py`
  - Add config-contract tests for valid trees, invalid trees, method restrictions, and token-count inference.
- Modify: `tests/engine/test_arg_utils.py`
  - Add CLI parsing tests proving `--speculative-config` accepts the new subfield and that no top-level shorthand exists.
- Modify: `vllm/v1/spec_decode/llm_base_proposer.py`
  - Store the parsed tree on the proposer and add a single runtime rejection hook for built-in upstream v023 proposers.
- Create: `tests/v1/spec_decode/test_speculative_token_tree.py`
  - Add a lightweight unit test for the runtime rejection hook without requiring model downloads or backend initialization.
- Modify: `docs/features/speculative_decoding/README.md`
  - Document the new `speculative_token_tree` key, its method limits, and the current “recognized but not executed upstream” status.

### Task 1: Add `SpeculativeConfig` Field, Parsing, and Validation

**Files:**
- Modify: `vllm/config/speculative.py`
- Modify: `tests/test_config.py`

**Interfaces:**
- Consumes: Existing `SpeculativeConfig` dataclass and `compute_hash()` behavior.
- Produces:
  - `SpeculativeConfig.speculative_token_tree: str | None`
  - `SpeculativeConfig.parsed_speculative_token_tree -> tuple[tuple[Any, ...], ...] | None`
  - `SpeculativeConfig.use_speculative_token_tree() -> bool`

- [ ] **Step 1: Write the failing config tests**

Add these tests near the existing speculative-config tests in `tests/test_config.py`:

```python
def _make_tree_enabled_spec_config(**overrides) -> SpeculativeConfig:
    target_model_config = ModelConfig(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        trust_remote_code=True,
    )
    kwargs = {
        "model": "yuhuili/EAGLE-LLaMA3-Instruct-8B",
        "method": "eagle",
        "target_model_config": target_model_config,
        "target_parallel_config": ParallelConfig(),
    }
    kwargs.update(overrides)
    return SpeculativeConfig(**kwargs)


def test_speculative_token_tree_infers_num_speculative_tokens():
    speculative_config = _make_tree_enabled_spec_config(
        speculative_token_tree="[(0,), (0, 0), (0, 1)]",
    )

    assert speculative_config.num_speculative_tokens == 3
    assert speculative_config.parsed_speculative_token_tree == (
        (0,),
        (0, 0),
        (0, 1),
    )
    assert speculative_config.use_speculative_token_tree() is True


def test_speculative_token_tree_rejects_missing_parent():
    with pytest.raises(ValidationError, match="parent path"):
        _make_tree_enabled_spec_config(
            speculative_token_tree="[(0, 0)]",
            num_speculative_tokens=1,
        )


def test_speculative_token_tree_rejects_token_count_mismatch():
    with pytest.raises(ValidationError, match="must match len"):
        _make_tree_enabled_spec_config(
            speculative_token_tree="[(0,), (0, 0)]",
            num_speculative_tokens=3,
        )


def test_speculative_token_tree_rejects_unsupported_method():
    with pytest.raises(ValidationError, match="only supported for"):
        SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=1,
            prompt_lookup_min=1,
            prompt_lookup_max=1,
            speculative_token_tree="[(0,)]",
        )
```

- [ ] **Step 2: Run the config tests and confirm they fail**

Run:

```bash
source /root/venvs/vllm-ascend/bin/activate
cd /root/worktrees/vllm-spec-tree-v023
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/test_config.py -k speculative_token_tree -v
```

Expected: FAIL with `SpeculativeConfig` rejecting the unknown `speculative_token_tree` field or missing helper attributes.

- [ ] **Step 3: Implement the field, parser, method gating, and token inference**

Update `vllm/config/speculative.py` with these changes:

```python
import ast
import copy
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal, get_args
```

Add the field next to the other advanced-control fields:

```python
    speculative_token_tree: str | None = None
    """Tree structure for speculative token generation.

    The value must be a string that can be parsed by ast.literal_eval into an
    iterable of non-empty, comparable, parent-closed paths.
    """
```

Add helpers inside `SpeculativeConfig`:

```python
    @staticmethod
    def _parse_speculative_token_tree(
        value: str | None,
    ) -> tuple[tuple[Any, ...], ...] | None:
        if value is None:
            return None

        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(
                f"speculative_token_tree must be parsable by ast.literal_eval: {value!r}"
            ) from exc

        if isinstance(parsed, (str, bytes)) or not isinstance(parsed, Iterable):
            raise ValueError(
                "speculative_token_tree must parse to a non-string iterable of paths."
            )

        normalized: list[tuple[Any, ...]] = []
        for idx, raw_path in enumerate(parsed):
            if isinstance(raw_path, (str, bytes)) or not isinstance(raw_path, Iterable):
                raise ValueError(
                    f"speculative_token_tree entry {idx} must be a non-string iterable path."
                )
            path = tuple(raw_path)
            if len(path) == 0:
                raise ValueError("speculative_token_tree paths must be non-empty.")
            normalized.append(path)

        if len(set(normalized)) != len(normalized):
            raise ValueError("speculative_token_tree paths must be unique.")

        try:
            normalized = sorted(normalized)
        except TypeError as exc:
            raise ValueError(
                "speculative_token_tree paths must be comparable for deterministic ordering."
            ) from exc

        normalized_set = set(normalized)
        for path in normalized:
            if len(path) > 1 and path[:-1] not in normalized_set:
                raise ValueError(
                    f"speculative_token_tree path {path!r} is missing parent path {path[:-1]!r}."
                )

        return tuple(normalized)

    @property
    def parsed_speculative_token_tree(self) -> tuple[tuple[Any, ...], ...] | None:
        return self._parse_speculative_token_tree(self.speculative_token_tree)

    def use_speculative_token_tree(self) -> bool:
        return self.parsed_speculative_token_tree is not None
```

Infer `num_speculative_tokens` in `__post_init__` before the existing `num_speculative_tokens is None` validation block:

```python
        parsed_tree = self.parsed_speculative_token_tree
        if parsed_tree is not None and self.num_speculative_tokens is None:
            self.num_speculative_tokens = len(parsed_tree)
```

Extend `compute_hash()` so tree shape affects the graph hash:

```python
        if self.use_speculative_token_tree():
            factors.append(self.parsed_speculative_token_tree)
```

Add method and count validation in `_verify_args()` before `verify_equal_vocab_size_if_draft_model()`:

```python
        parsed_tree = self.parsed_speculative_token_tree
        if parsed_tree is not None:
            if not self.use_eagle():
                raise ValueError(
                    "speculative_token_tree is only supported for eagle, eagle3, mtp, and dflash."
                )
            if self.num_speculative_tokens != len(parsed_tree):
                raise ValueError(
                    "num_speculative_tokens must match len(parsed_speculative_token_tree)."
                )
```

- [ ] **Step 4: Run the config tests and confirm they pass**

Run:

```bash
source /root/venvs/vllm-ascend/bin/activate
cd /root/worktrees/vllm-spec-tree-v023
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/test_config.py -k speculative_token_tree -v
```

Expected: PASS for all four new `speculative_token_tree` tests.

- [ ] **Step 5: Commit the config contract changes**

```bash
cd /root/worktrees/vllm-spec-tree-v023
git add vllm/config/speculative.py tests/test_config.py
git commit -m "feat: add speculative token tree config contract"
```

### Task 2: Prove CLI Parsing and Add Runtime Rejection Hook

**Files:**
- Modify: `tests/engine/test_arg_utils.py`
- Modify: `vllm/v1/spec_decode/llm_base_proposer.py`
- Create: `tests/v1/spec_decode/test_speculative_token_tree.py`

**Interfaces:**
- Consumes:
  - `SpeculativeConfig.speculative_token_tree`
  - `SpeculativeConfig.use_speculative_token_tree()`
  - `SpeculativeConfig.parsed_speculative_token_tree`
- Produces:
  - `SpecDecodeBaseProposer.parsed_speculative_token_tree: tuple[tuple[Any, ...], ...] | None`
  - `SpecDecodeBaseProposer._raise_if_speculative_token_tree_unimplemented() -> None`

- [ ] **Step 1: Write the failing CLI and runtime tests**

Add these parser tests to `tests/engine/test_arg_utils.py`:

```python
def test_speculative_config_accepts_speculative_token_tree_subfield():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    args = parser.parse_args(
        [
            "--speculative-config",
            '{"method":"eagle","model":"dummy","speculative_token_tree":"[(0,), (0, 0)]"}',
        ]
    )

    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.speculative_config["speculative_token_tree"] == "[(0,), (0, 0)]"


def test_no_top_level_speculative_token_tree_flag_exists():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    with pytest.raises(SystemExit):
        parser.parse_args(["--speculative-token-tree", "[(0,)]"])
```

Create `tests/v1/spec_decode/test_speculative_token_tree.py` with a lightweight runtime-hook test:

```python
from types import SimpleNamespace

import pytest

from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer


def test_runtime_rejection_hook_raises_for_tree_mode():
    proposer = object.__new__(SpecDecodeBaseProposer)
    proposer.speculative_config = SimpleNamespace(
        use_speculative_token_tree=lambda: True,
        method="eagle",
    )

    with pytest.raises(NotImplementedError, match="speculative_token_tree"):
        SpecDecodeBaseProposer._raise_if_speculative_token_tree_unimplemented(proposer)


def test_runtime_rejection_hook_is_noop_without_tree_mode():
    proposer = object.__new__(SpecDecodeBaseProposer)
    proposer.speculative_config = SimpleNamespace(
        use_speculative_token_tree=lambda: False,
        method="eagle",
    )

    SpecDecodeBaseProposer._raise_if_speculative_token_tree_unimplemented(proposer)
```

- [ ] **Step 2: Run the parser and runtime tests and confirm they fail**

Run:

```bash
source /root/venvs/vllm-ascend/bin/activate
cd /root/worktrees/vllm-spec-tree-v023
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/engine/test_arg_utils.py -k speculative_token_tree -v
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/v1/spec_decode/test_speculative_token_tree.py -v
```

Expected:

- parser test may already pass for the subfield but should fail for the missing top-level-flag expectation if the test file is not yet present
- runtime test should fail with `AttributeError` because `_raise_if_speculative_token_tree_unimplemented` does not exist yet

- [ ] **Step 3: Implement the proposer runtime rejection hook**

Update `vllm/v1/spec_decode/llm_base_proposer.py` in `SpecDecodeBaseProposer.__init__` right after `self.speculative_config = vllm_config.speculative_config`:

```python
        self.parsed_speculative_token_tree = (
            self.speculative_config.parsed_speculative_token_tree
        )
        self._raise_if_speculative_token_tree_unimplemented()
```

Add the hook near the other `_raise_if_*` helpers:

```python
    def _raise_if_speculative_token_tree_unimplemented(self):
        if not self.speculative_config.use_speculative_token_tree():
            return

        raise NotImplementedError(
            "speculative_token_tree is recognized by upstream v023 config, "
            "but tree execution is not implemented for the built-in proposer "
            "backends yet."
        )
```

Do not modify `vllm/engine/arg_utils.py` unless the parser tests expose a real bug. The intended outcome for this task is that the existing `--speculative-config` JSON path already carries the new subfield.

- [ ] **Step 4: Run the parser and runtime tests and confirm they pass**

Run:

```bash
source /root/venvs/vllm-ascend/bin/activate
cd /root/worktrees/vllm-spec-tree-v023
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/engine/test_arg_utils.py -k speculative_token_tree -v
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/v1/spec_decode/test_speculative_token_tree.py -v
```

Expected: PASS for both parser tests and both runtime-hook tests.

- [ ] **Step 5: Commit the parser and runtime rejection changes**

```bash
cd /root/worktrees/vllm-spec-tree-v023
git add \
  tests/engine/test_arg_utils.py \
  vllm/v1/spec_decode/llm_base_proposer.py \
  tests/v1/spec_decode/test_speculative_token_tree.py
git commit -m "test: cover speculative token tree CLI and runtime rejection"
```

### Task 3: Document the New Subfield and Verify Targeted Regression

**Files:**
- Modify: `docs/features/speculative_decoding/README.md`

**Interfaces:**
- Consumes:
  - `speculative_token_tree` contract from `SpeculativeConfig`
  - Runtime rejection behavior from `SpecDecodeBaseProposer`
- Produces:
  - User-facing docs describing the subfield, method limits, token-count inference, and current runtime limitation

- [ ] **Step 1: Add the user-facing docs**

Update `docs/features/speculative_decoding/README.md` in the `--speculative-config` section.

Add a new row to the “Common keys” table:

```markdown
| `speculative_token_tree` | `string` | `None` | Tree structure for speculative token generation. Only accepted for `eagle`, `eagle3`, `mtp`, and `dflash`. The value must be a string parseable by `ast.literal_eval` into a parent-closed iterable of non-empty paths. If `num_speculative_tokens` is omitted, vLLM infers it as the number of tree nodes. |
```

Add a note directly below the common-keys table:

```markdown
!!! note
    In upstream v023, `speculative_token_tree` is currently a validated
    `--speculative-config` subfield and part of the public speculative-decoding
    contract, but the built-in proposer backends still reject tree execution at
    runtime. This makes the field available for downstream/backend-specific
    implementations without silently pretending that generic upstream tree
    execution already exists.
```

Add a method-limits note in the same section:

```markdown
- `speculative_token_tree` is limited to `eagle`, `eagle3`, `mtp`, and `dflash` in this release.
- Other speculative methods may be evaluated for tree support in a later phase.
```

- [ ] **Step 2: Verify the doc text landed in the right place**

Run:

```bash
cd /root/worktrees/vllm-spec-tree-v023
rg -n "speculative_token_tree|validated.*subfield|limited to `eagle`" docs/features/speculative_decoding/README.md
```

Expected: three or more matches showing the new table row and both explanatory notes.

- [ ] **Step 3: Run the focused regression suite**

Run:

```bash
source /root/venvs/vllm-ascend/bin/activate
cd /root/worktrees/vllm-spec-tree-v023
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/test_config.py -k speculative_token_tree -v
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/engine/test_arg_utils.py -k speculative_token_tree -v
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/v1/spec_decode/test_speculative_token_tree.py -v
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/test_config.py::test_eagle_draft_model_config -v
```

Expected:

- all new `speculative_token_tree` tests pass
- `test_eagle_draft_model_config` still passes as a guard that the config changes did not break existing EAGLE draft-model setup

- [ ] **Step 4: Commit the docs and final verification state**

```bash
cd /root/worktrees/vllm-spec-tree-v023
git add docs/features/speculative_decoding/README.md
git commit -m "docs: describe speculative token tree support"
```

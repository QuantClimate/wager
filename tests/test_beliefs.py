"""Tests for xarray-backed Belief and typed ingestion constructors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

from wager import Belief


class _FakeInferenceData:
    """Minimal ArviZ 0.x InferenceData duck-type without importing arviz."""

    def __init__(self, **groups: xr.Dataset) -> None:
        self._groups = groups
        for name, ds in groups.items():
            setattr(self, name, ds)

    def groups(self) -> list[str]:
        return list(self._groups.keys())


def test_datatree_preserves_chains_and_coords() -> None:
    ds = xr.Dataset(
        {
            "forecast": xr.DataArray(
                np.arange(24.0).reshape(2, 4, 3),
                dims=("chain", "draw", "horizon"),
                coords={"horizon": [1, 2, 3]},
            )
        }
    )
    dt = xr.DataTree.from_dict({"posterior_predictive": ds})

    b1 = Belief.from_datatree(dt)
    assert isinstance(b1, Belief)
    assert b1.sample_dims == ("chain", "draw")
    assert b1.n_chains == 2
    assert b1.n_samples == 8
    assert list(b1["forecast"].coords["horizon"].values) == [1, 2, 3]
    assert b1.stacked()["forecast"].dims == ("sample", "horizon")

    b2 = Belief.from_datatree(dt.children["posterior_predictive"])
    assert b2.n_samples == 8
    assert b2.sample_dims == ("chain", "draw")


def test_datatree_and_inferencedata_group_resolution() -> None:
    post = xr.Dataset({"theta": (("chain", "draw"), np.ones((2, 5)))})
    pp = xr.Dataset({"y_rep": (("chain", "draw"), np.zeros((2, 5)))})

    dt = xr.DataTree.from_dict({"posterior": post, "posterior_predictive": pp})
    assert Belief.from_datatree(dt).variables == ("theta",)
    assert Belief.from_datatree(dt, group="posterior_predictive").variables == (
        "y_rep",
    )
    with pytest.raises(KeyError, match="Available groups"):
        Belief.from_datatree(dt, group="missing")

    idata = _FakeInferenceData(posterior=post, posterior_predictive=pp)
    assert Belief.from_inferencedata(idata).variables == ("theta",)
    assert Belief.from_inferencedata(idata, group="posterior_predictive").variables == (
        "y_rep",
    )

    ambig = xr.DataTree.from_dict({"prior": post, "posterior_predictive": pp})
    with pytest.raises(ValueError, match="Ambiguous DataTree"):
        Belief.from_datatree(ambig)


def test_dataset_dataarray_mapping_and_narwhals_dataframe() -> None:
    ds = xr.Dataset({"x": (("draw", "chain"), np.zeros((6, 2)))})
    b_ds = Belief.from_dataset(ds)
    assert b_ds.sample_dims == ("chain", "draw")
    assert b_ds["x"].dims == ("chain", "draw")

    da = xr.DataArray(np.arange(4.0), dims=("draw",), name="demand")
    b_da = Belief.from_dataarray(da)
    assert b_da.sample_dims == ("sample",)
    assert b_da.n_chains is None
    assert b_da.variables == ("demand",)
    assert Belief.from_dataarray(da, name="orders").variables == ("orders",)

    b_map = Belief.from_mapping({"a": [1.0, 2.0, 3.0], "b": np.ones((3, 2))})
    assert b_map.sample_dims == ("sample",)
    assert b_map.n_samples == 3
    assert b_map["b"].shape == (3, 2)

    # Real DataFrame via Narwhals (including Pandas nullable Float64 dtype)
    df = pd.DataFrame({"x": pd.Series([10.0, 20.0], dtype="Float64"), "y": [1, 2]})
    b_df = Belief.from_dataframe(df)
    assert b_df.sample_dims == ("sample",)
    assert b_df.n_samples == 2
    assert b_df.variables == ("x", "y")


def test_vars_selection_and_validation_errors() -> None:
    ds = xr.Dataset(
        {
            "x": (("sample",), np.array([1.0, 2.0])),
            "label": (("sample",), np.array(["a", "b"])),
        }
    )
    with pytest.raises(ValueError, match="must be numeric"):
        Belief.from_dataset(ds)

    b = Belief.from_dataset(ds, vars=["x"])
    assert b.variables == ("x",)
    assert b.select(["x"]).variables == ("x",)

    with pytest.raises(KeyError, match="not found"):
        Belief.from_dataset(ds, vars=["missing"])

    with pytest.raises(ValidationError):
        Belief.from_dataset(12345)  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="missing sample_dims"):
        Belief(xr.Dataset({"x": (("other",), [1.0, 2.0])}), sample_dims=("sample",))

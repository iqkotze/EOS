"""Test server endpoints directly calling the endpoint function (unit tests)."""

from typing import Any

import numpy as np
import pytest

from akkudoktoreos.server.eos import (
    fastapi_prediction_dataframe_get,
    fastapi_strompreis,
)
from akkudoktoreos.server.rest.error import EOSProblem
from akkudoktoreos.utils.datetimeutil import to_duration


class _FakeConfig:
    def __init__(self):
        self.settings = None

    def merge_settings(self, settings):
        self.settings = settings


class _FakeEms:
    def __init__(self):
        self.run_kwargs = None

    async def run(self, **kwargs):
        self.run_kwargs = kwargs


class TestServerEndpointDirect:
    @pytest.mark.asyncio
    async def test_fastapi_strompreis(self, monkeypatch):
        class _FakePrediction:
            def __init__(self):
                self.key_to_array_kwargs = None

            async def key_to_array(self, **kwargs):
                self.key_to_array_kwargs = kwargs

                # two hours of hourly values
                return np.array([4.0, 16.0])

        config = _FakeConfig()
        ems = _FakeEms()
        prediction = _FakePrediction()

        monkeypatch.setattr(
            "akkudoktoreos.server.eos.get_config",
            lambda: config,
        )
        monkeypatch.setattr(
            "akkudoktoreos.server.eos.get_ems",
            lambda: ems,
        )
        monkeypatch.setattr(
            "akkudoktoreos.server.eos.get_prediction",
            lambda: prediction,
        )

        result = await fastapi_strompreis()

        assert ems.run_kwargs is not None
        assert prediction.key_to_array_kwargs is not None
        assert result == [4.0, 16.0]

        assert ems.run_kwargs == {
            "mode": ems.run_kwargs["mode"],  # see below
            "force_update": True,
        }

        kwargs = prediction.key_to_array_kwargs

        assert kwargs["key"] == "elecprice_marketprice_wh"
        assert kwargs["interval"] == to_duration("1 hour")
        assert kwargs["fill_method"] == "ffill"
        assert kwargs["resample_method"] == "interval_mean"


class _FakeDataframePrediction:
    """Prediction with two keys whose dataframe creation fails with ``error``."""

    record_keys = ["pv_a", "pv_b"]
    ems_start_datetime = None
    end_datetime = None
    error: Exception = ValueError("invalid interval")

    async def keys_to_dataframe(self, **kwargs: Any) -> None:
        raise self.error


class TestPredictionDataframeEndpoint:
    """Error responses of GET /v1/prediction/dataframe."""

    @pytest.fixture(autouse=True)
    def prediction(self, monkeypatch: pytest.MonkeyPatch) -> _FakeDataframePrediction:
        prediction = _FakeDataframePrediction()
        monkeypatch.setattr("akkudoktoreos.server.eos.get_prediction", lambda: prediction)
        return prediction

    @staticmethod
    async def _problem(
        keys: list[str], start_datetime: str | None = None, end_datetime: str | None = None
    ) -> EOSProblem:
        with pytest.raises(EOSProblem) as problem:
            await fastapi_prediction_dataframe_get(
                keys=keys,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                interval=None,
                fill_method=None,
                resample_method="interval_mean",
                dropna=True,
                boundary="context",
                align_to_interval=False,
            )
        return problem.value

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("start_datetime", "not-a-date"),
            ("end_datetime", "not-a-date"),
            ("start_datetime", "inf"),
        ],
    )
    async def test_invalid_datetime_is_a_client_error(self, field: str, value: str) -> None:
        problem = await self._problem(keys=["pv_a"], **{field: value})

        assert problem.status == 400
        assert value in problem.detail
        assert problem.cause is None

    @pytest.mark.asyncio
    async def test_unknown_key_is_not_found(self) -> None:
        problem = await self._problem(keys=["pv_a", "nope"])

        assert problem.status == 404
        assert "nope" in problem.detail

    @pytest.mark.asyncio
    async def test_dataframe_error_names_no_single_key(self) -> None:
        problem = await self._problem(keys=["pv_a", "pv_b"])

        assert problem.status == 400
        assert "invalid interval" in problem.detail
        assert "'pv_b'" not in problem.detail

    @pytest.mark.asyncio
    async def test_server_fault_is_not_turned_into_a_client_error(
        self, prediction: _FakeDataframePrediction
    ) -> None:
        """Unexpected errors reach the 500 handler instead of becoming a 400."""
        prediction.error = RuntimeError("database closed")

        with pytest.raises(RuntimeError):
            await fastapi_prediction_dataframe_get(
                keys=["pv_a"],
                start_datetime=None,
                end_datetime=None,
                interval=None,
                fill_method=None,
                resample_method="interval_mean",
                dropna=True,
                boundary="context",
                align_to_interval=False,
            )

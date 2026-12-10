from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    DotProduct,
    ExpSineSquared,
    Kernel,
    RBF,
    RationalQuadratic,
    WhiteKernel,
)

from .spatial_motifs import SpatialMotifBank


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
CountBucket = tuple[int, int, float]
FactorBucket = tuple[float, float, float, float, float]
ProbabilityBucket = tuple[float, float, float]
WeightedTimeValue = tuple[str, int, float]
KernelFamilyWeight = tuple[str, float]
LOCAL_PERTURBATION_TYPES = ("zero", "low_amplitude")
PERIODIC_TRANSITION_MODES = ("speed_like", "flow_like", "occupancy_like")
SECONDS_PER_DAY = 24 * 60 * 60
SECONDS_PER_WEEK = 7 * SECONDS_PER_DAY
SECONDS_PER_MONTH = 30 * SECONDS_PER_DAY

KERNEL_FAMILIES = (
    "periodic",
    "periodic_transition",
    "rbf",
    "rational_quadratic",
    "linear",
    "white",
    "constant",
)
DEFAULT_SAMPLING_INTERVALS: tuple[WeightedTimeValue, ...] = (
    ("5min", 5 * 60, 4.0),
    ("10min", 10 * 60, 3.0),
    ("30min", 30 * 60, 1.0),
    ("1h", 60 * 60, 4.0),
    ("6h", 6 * 60 * 60, 1.0),
    ("12h", 12 * 60 * 60, 1.0),
    ("1d", SECONDS_PER_DAY, 3.0),
)
DEFAULT_PERIOD_DURATIONS: tuple[WeightedTimeValue, ...] = (
    ("1h", 60 * 60, 1.0),
    ("12h", 12 * 60 * 60, 1.0),
    ("1d", SECONDS_PER_DAY, 4.0),
    ("1w", SECONDS_PER_WEEK, 4.0),
    ("1m", SECONDS_PER_MONTH, 4.0),
)
DEFAULT_KERNEL_FAMILY_WEIGHTS: tuple[KernelFamilyWeight, ...] = (
    ("periodic", 4.0),
    ("periodic_transition", 4.0),
    ("rbf", 1.0),
    ("rational_quadratic", 1.0),
    ("linear", 1.0),
    ("white", 1.0),
    ("constant", 1.0),
)


class PeriodicTransitionProcess(Kernel):
    """structured periodic-transition periodic plateau kernel with explicit transition shape."""

    def __init__(
        self,
        mode: str = "speed_like",
        period_steps: int = 288,
        weekly_period_steps: int = 2016,
        transition_width: float = 8.0,
        plateau_duration: float = 64.0,
        depth: float = 0.75,
        event_probability: float = 0.02,
        event_scale: float = 0.45,
        noise_scale: float = 0.05,
        residual_scale: float = 0.04,
        total_length: int = 500,
        sampling_interval_seconds: int | None = None,
        period_name: str | None = None,
        period_seconds: int | None = None,
    ) -> None:
        self.mode = mode
        self.period_steps = period_steps
        self.weekly_period_steps = weekly_period_steps
        self.transition_width = transition_width
        self.plateau_duration = plateau_duration
        self.depth = depth
        self.event_probability = event_probability
        self.event_scale = event_scale
        self.noise_scale = noise_scale
        self.residual_scale = residual_scale
        self.total_length = total_length
        self.sampling_interval_seconds = sampling_interval_seconds
        self.period_name = period_name
        self.period_seconds = period_seconds

    def __call__(
        self,
        X: FloatArray,
        Y: FloatArray | None = None,
        eval_gradient: bool = False,
    ) -> FloatArray | tuple[FloatArray, FloatArray]:
        if eval_gradient:
            if Y is not None:
                raise ValueError("Gradient can only be evaluated when Y is None.")
        left = self._profile_from_normalized_time(X[:, 0])
        right = left if Y is None else self._profile_from_normalized_time(Y[:, 0])
        covariance = np.outer(left, right)
        phase_distance = self._periodic_phase_distance(X[:, 0], X[:, 0] if Y is None else Y[:, 0])
        local = np.exp(-0.5 * (phase_distance / max(self.transition_width, 1e-6)) ** 2)
        covariance = covariance + 0.08 * local
        if Y is None:
            covariance = covariance + 1e-6 * np.eye(covariance.shape[0])
        if eval_gradient:
            return covariance, np.empty((*covariance.shape, 0), dtype=np.float64)
        return covariance

    def diag(self, X: FloatArray) -> FloatArray:
        return np.diag(self(X))

    def is_stationary(self) -> bool:
        return False

    def __repr__(self) -> str:
        return (
            "PeriodicTransitionProcess("
            f"mode={self.mode!r}, "
            f"period_steps={self.period_steps}, "
            f"period_name={self.period_name!r}, "
            f"transition_width={self.transition_width}, "
            f"plateau_duration={self.plateau_duration}, "
            f"depth={self.depth}, "
            f"event_probability={self.event_probability}, "
            f"event_scale={self.event_scale})"
        )

    __str__ = __repr__

    def sample_series(
        self,
        total_length: int,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, dict[str, Any]]:
        time = np.arange(total_length, dtype=np.float64)
        params = self._sample_series_parameters(rng)
        phase = np.mod(time + params["phase_shift"], self.period_steps)
        daily = self._daily_template(phase, params)
        daily = self._add_smooth_residual(daily, params["residual_scale"], rng)
        weekly = 1.0 + params["weekly_strength"] * np.sin(
            2.0
            * np.pi
            * (time + params["weekly_phase"])
            / max(self.weekly_period_steps, 1)
        )
        clean = params["offset"] + params["amplitude"] * daily * weekly
        values = clean + self._ar_noise(total_length, params["noise_scale"], rng)
        values = self._add_sparse_events(values, params, rng)
        metadata = {
            "type": "PeriodicTransitionProcess",
            "mode": self.mode,
            "period_steps": int(self.period_steps),
            "period_name": self.period_name,
            "period_seconds": self.period_seconds,
            "sampling_interval_seconds": self.sampling_interval_seconds,
            "weekly_period_steps": int(self.weekly_period_steps),
            "transition_width": float(self.transition_width),
            "plateau_duration": float(self.plateau_duration),
            "depth": float(self.depth),
            "event_probability": float(self.event_probability),
            "event_scale": float(self.event_scale),
            "noise_scale": float(self.noise_scale),
            "residual_scale": float(self.residual_scale),
            "series_parameters": params,
        }
        return self._standardize(values), metadata

    def _profile_from_normalized_time(self, normalized_time: FloatArray) -> FloatArray:
        steps = np.asarray(normalized_time, dtype=np.float64) * max(
            int(self.total_length) - 1,
            1,
        )
        phase = np.mod(steps, self.period_steps)
        params = {
            "phase_shift": 0.0,
            "amplitude": 1.0,
            "offset": 0.0,
            "noise_scale": self.noise_scale,
            "residual_scale": self.residual_scale,
            "event_probability": self.event_probability,
            "event_scale": self.event_scale,
            "weekly_strength": 0.0,
            "weekly_phase": 0.0,
        }
        return self._standardize(self._daily_template(phase, params))

    def _periodic_phase_distance(
        self,
        left: FloatArray,
        right: FloatArray,
    ) -> FloatArray:
        left_steps = np.asarray(left, dtype=np.float64) * max(int(self.total_length) - 1, 1)
        right_steps = np.asarray(right, dtype=np.float64) * max(int(self.total_length) - 1, 1)
        distance = np.abs(np.subtract.outer(left_steps, right_steps))
        wrapped = np.mod(distance, self.period_steps)
        return np.minimum(wrapped, self.period_steps - wrapped)

    def _sample_series_parameters(self, rng: np.random.Generator) -> dict[str, float]:
        period_scale = float(self.period_steps) / 288.0
        if self.mode == "speed_like":
            phase_std = 10.0 * period_scale
            amplitude_range = (0.85, 1.25)
            offset_std = 0.12
        elif self.mode == "flow_like":
            phase_std = 10.0 * period_scale
            amplitude_range = (0.75, 1.35)
            offset_std = 0.18
        else:
            phase_std = 9.0 * period_scale
            amplitude_range = (0.70, 1.15)
            offset_std = 0.10
        return {
            "phase_shift": float(rng.normal(0.0, phase_std)),
            "amplitude": float(rng.uniform(*amplitude_range)),
            "offset": float(rng.normal(0.0, offset_std)),
            "noise_scale": float(self.noise_scale * rng.uniform(0.75, 1.35)),
            "residual_scale": float(self.residual_scale * rng.uniform(0.75, 1.35)),
            "event_probability": float(self.event_probability * rng.uniform(0.6, 1.4)),
            "event_scale": float(self.event_scale * rng.uniform(0.7, 1.3)),
            "weekly_strength": float(rng.uniform(0.03, 0.12)),
            "weekly_phase": float(rng.uniform(0.0, self.weekly_period_steps)),
        }

    def _daily_template(
        self,
        phase: FloatArray,
        params: dict[str, float],
    ) -> FloatArray:
        phase_shift = float(params["phase_shift"])
        period_scale = float(self.period_steps) / 288.0
        if self.mode == "speed_like":
            center = 149.0 * period_scale + 0.25 * phase_shift
            start = center - 0.5 * self.plateau_duration
            end = center + 0.5 * self.plateau_duration
            template = np.ones_like(phase, dtype=np.float64)
            template -= self.depth * self._periodic_box(
                phase,
                start,
                end,
                self.transition_width,
            )
            if self.depth > 0.7:
                template -= 0.22 * self._periodic_box(
                    phase,
                    43.0 * period_scale + 0.1 * phase_shift,
                    61.0 * period_scale + 0.1 * phase_shift,
                    max(3.0 * period_scale, 0.6 * self.transition_width, 1e-3),
                )
            return np.clip(template, 0.04, 1.15)

        if self.mode == "flow_like":
            baseline = -0.62
            center = 133.0 * period_scale + 0.15 * phase_shift
            start = center - 0.5 * self.plateau_duration
            end = center + 0.5 * self.plateau_duration
            height = self.depth
        else:
            baseline = -0.15
            center = 131.0 * period_scale + 0.15 * phase_shift
            start = center - 0.5 * self.plateau_duration
            end = center + 0.5 * self.plateau_duration
            height = 0.8 * self.depth

        template = np.full_like(phase, baseline, dtype=np.float64)
        template += height * self._periodic_box(
            phase,
            start,
            end,
            self.transition_width,
        )
        if self.mode == "occupancy_like":
            template += 0.22 * self._periodic_box(
                phase,
                88.0 * period_scale + 0.1 * phase_shift,
                128.0 * period_scale + 0.1 * phase_shift,
                max(4.0 * period_scale, 0.6 * self.transition_width, 1e-3),
            )
        return template

    def _periodic_box(
        self,
        phase: FloatArray,
        start: float,
        end: float,
        width: float,
    ) -> FloatArray:
        start = start % self.period_steps
        end = end % self.period_steps
        if start <= end:
            return self._box(phase, start, end, width)
        return np.maximum(
            self._box(phase, start, float(self.period_steps), width),
            self._box(phase, 0.0, end, width),
        )

    @staticmethod
    def _box(phase: FloatArray, start: float, end: float, width: float) -> FloatArray:
        width = max(float(width), 1e-6)
        left = 1.0 / (1.0 + np.exp(-(phase - start) / width))
        right = 1.0 / (1.0 + np.exp((phase - end) / width))
        return left * right

    def _add_smooth_residual(
        self,
        values: FloatArray,
        scale: float,
        rng: np.random.Generator,
    ) -> FloatArray:
        noise = rng.normal(0.0, scale, size=len(values))
        window = max(5, int(round(self.period_steps / 32)))
        if window % 2 == 0:
            window += 1
        kernel = np.hanning(window)
        kernel /= kernel.sum()
        padded = np.pad(noise, (window // 2, window // 2), mode="wrap")
        return values + np.convolve(padded, kernel, mode="valid")

    @staticmethod
    def _ar_noise(
        length: int,
        scale: float,
        rng: np.random.Generator,
    ) -> FloatArray:
        noise = np.zeros(length, dtype=np.float64)
        innovation = rng.normal(0.0, scale, size=length)
        coefficient = float(rng.uniform(0.45, 0.78))
        for index in range(1, length):
            noise[index] = coefficient * noise[index - 1] + innovation[index]
        return noise

    def _add_sparse_events(
        self,
        values: FloatArray,
        params: dict[str, float],
        rng: np.random.Generator,
    ) -> FloatArray:
        output = values.copy()
        starts = np.flatnonzero(rng.random(len(values)) < params["event_probability"])
        for start in starts:
            width = int(rng.integers(1, 6 if self.mode == "speed_like" else 9))
            stop = min(len(values), start + width)
            event_time = np.arange(stop - start, dtype=np.float64)
            pulse = np.exp(-0.5 * (event_time / max(width / 3.0, 1.0)) ** 2)
            sign = -1.0 if self.mode == "speed_like" and rng.random() < 0.85 else 1.0
            if self.mode != "speed_like" and rng.random() < 0.25:
                sign = -1.0
            output[start:stop] += sign * params["event_scale"] * pulse
        return output

    @staticmethod
    def _standardize(values: FloatArray) -> FloatArray:
        std = float(values.std())
        return values - values.mean() if std < 1e-8 else (values - values.mean()) / std


class HiSTPrior:
    """Generate synthetic spatio-temporal tasks with the HiSTPrior model.

    The three core generation steps follow the paper terminology:

    1. :meth:`sample_structure` samples the spatial and cross-variable structures.
    2. :meth:`sample_temporal_sources` draws processes for ``R_s × R_c``.
    3. :meth:`compose_spatio_temporal` performs hierarchical composition.
    """

    def __init__(
        self,
        num_nodes_range: tuple[int, int] = (12, 30),
        sequence_length: int = 500,
        min_variable_num: int = 1,
        max_variable_num: int = 1,
        max_node_variable_count: int | None = None,
        max_masked_ratio: float = 0.3,
        spatial_source_ratio_range: tuple[float, float] = (0.05, 0.2),
        root_variable_ratio_range: tuple[float, float] = (0.05, 0.2),
        neighbor_coefficient: float = 0.5,
        neighbor_exponent: float = 0.65,
        min_neighbors: int = 5,
        max_kernels: int = 5,
        sampling_intervals: (
            tuple[WeightedTimeValue, ...] | list[WeightedTimeValue] | None
        ) = None,
        period_durations: (
            tuple[WeightedTimeValue, ...] | list[WeightedTimeValue] | None
        ) = None,
        kernel_family_weights: (
            tuple[KernelFamilyWeight, ...] | list[KernelFamilyWeight] | None
        ) = None,
        max_delay: int = 12,
        max_history_length: int = 3,
        mixing_coefficient_range: tuple[float, float] = (0.5, 0.9),
        edge_weight_range: tuple[float, float] = (0.2, 1.0),
        burn_in: int = 32,
        noise_scale: float = 0.08,
        observation_noise_scale: float = 0.02,
        min_temporal_autocorrelation: float = 0.05,
        max_attempts: int = 10,
        spatial_motifs: str | tuple[str, ...] | list[str] | None = None,
        generic_spatial_scm_probability: float = 0.5,
        node_count_buckets: tuple[CountBucket, ...] | list[CountBucket] | None = None,
        variable_count_buckets: tuple[CountBucket, ...] | list[CountBucket] | None = None,
        global_temporal_factor_presence_prob: float = 0.5,
        global_temporal_factor_strength_buckets: (
            tuple[FactorBucket, ...] | list[FactorBucket] | None
        ) = None,
        local_perturbations_prob: float = 0.02,
        local_perturbations_prob_buckets: (
            tuple[ProbabilityBucket, ...] | list[ProbabilityBucket] | None
        ) = None,
        perturbation_noise_scale: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self._validate_ranges(
            num_nodes_range,
            sequence_length,
            min_variable_num,
            max_variable_num,
            max_node_variable_count,
            max_masked_ratio,
            spatial_source_ratio_range,
            root_variable_ratio_range,
            neighbor_coefficient,
            neighbor_exponent,
            min_neighbors,
            max_delay,
            max_history_length,
        )
        if not 0.0 <= mixing_coefficient_range[0] <= mixing_coefficient_range[1] <= 1.0:
            raise ValueError(
                "mixing_coefficient_range must satisfy 0 <= min <= max <= 1."
            )
        if not 0.0 < edge_weight_range[0] <= edge_weight_range[1]:
            raise ValueError("edge_weight_range must satisfy 0 < min <= max.")

        self.num_nodes_range = num_nodes_range
        self.sequence_length = sequence_length
        self.min_variable_num = min_variable_num
        self.max_variable_num = max_variable_num
        self.max_node_variable_count = max_node_variable_count
        self.max_masked_ratio = max_masked_ratio
        self.spatial_source_ratio_range = spatial_source_ratio_range
        self.root_variable_ratio_range = root_variable_ratio_range
        self.neighbor_coefficient = neighbor_coefficient
        self.neighbor_exponent = neighbor_exponent
        self.min_neighbors = min_neighbors
        self.max_kernels = max_kernels
        self.sampling_intervals = self._normalize_weighted_time_values(
            sampling_intervals or DEFAULT_SAMPLING_INTERVALS,
            "sampling_intervals",
        )
        self.period_durations = self._normalize_weighted_time_values(
            period_durations or DEFAULT_PERIOD_DURATIONS,
            "period_durations",
        )
        self.kernel_family_weights = self._normalize_kernel_family_weights(
            kernel_family_weights or DEFAULT_KERNEL_FAMILY_WEIGHTS
        )
        self.max_delay = max_delay
        self.max_history_length = max_history_length
        self.mixing_coefficient_range = mixing_coefficient_range
        self.edge_weight_range = edge_weight_range
        self.burn_in = burn_in
        self.noise_scale = noise_scale
        self.observation_noise_scale = observation_noise_scale
        self.min_temporal_autocorrelation = min_temporal_autocorrelation
        self.max_attempts = max_attempts
        self.spatial_motifs = self._normalize_spatial_motifs(spatial_motifs)
        if not 0.0 <= generic_spatial_scm_probability <= 1.0:
            raise ValueError(
                "generic_spatial_scm_probability must lie in [0, 1]."
            )
        self.generic_spatial_scm_probability = float(
            generic_spatial_scm_probability
        )
        self.node_count_buckets = self._normalize_count_buckets(
            node_count_buckets,
            num_nodes_range,
            "node_count_buckets",
        )
        self.variable_count_buckets = self._normalize_count_buckets(
            variable_count_buckets,
            (min_variable_num, max_variable_num),
            "variable_count_buckets",
        )
        if not 0.0 <= global_temporal_factor_presence_prob <= 1.0:
            raise ValueError("global_temporal_factor_presence_prob must lie in [0, 1].")
        if not 0.0 <= local_perturbations_prob <= 1.0:
            raise ValueError("local_perturbations_prob must lie in [0, 1].")
        if perturbation_noise_scale < 0.0:
            raise ValueError("perturbation_noise_scale must be non-negative.")
        self.global_temporal_factor_presence_prob = float(global_temporal_factor_presence_prob)
        self.global_temporal_factor_strength_buckets = self._normalize_factor_buckets(
            global_temporal_factor_strength_buckets
        )
        self.local_perturbations_prob = float(local_perturbations_prob)
        self.local_perturbations_prob_buckets = self._normalize_probability_buckets(
            local_perturbations_prob_buckets,
            "local_perturbations_prob_buckets",
        )
        self.perturbation_noise_scale = float(perturbation_noise_scale)
        self._spatial_motif_bank = (
            SpatialMotifBank(
                max_delay=max_delay,
                spatial_source_ratio_range=spatial_source_ratio_range,
                random_state=random_state,
            )
            if self.spatial_motifs is not None
            else None
        )
        self._rng = np.random.default_rng(random_state)

    @staticmethod
    def _normalize_probability_buckets(
        buckets: tuple[ProbabilityBucket, ...] | list[ProbabilityBucket] | None,
        name: str,
    ) -> tuple[ProbabilityBucket, ...] | None:
        if buckets is None:
            return None

        normalized: list[ProbabilityBucket] = []
        for index, bucket in enumerate(buckets):
            if len(bucket) != 3:
                raise ValueError(f"{name} entries must be (min, max, weight).")
            lower, upper, weight = (float(value) for value in bucket)
            if not 0.0 <= lower <= upper <= 1.0:
                raise ValueError(
                    f"{name} must satisfy 0 <= min <= max <= 1, "
                    f"got bucket {index}: {bucket}."
                )
            if weight < 0.0:
                raise ValueError(f"{name}[{index}] weight must be non-negative.")
            normalized.append((lower, upper, weight))

        if not normalized:
            raise ValueError(f"{name} must not be empty.")
        if sum(bucket[2] for bucket in normalized) <= 0.0:
            raise ValueError(f"{name} must contain a positive weight.")
        return tuple(normalized)

    @staticmethod
    def _normalize_factor_buckets(
        buckets: tuple[FactorBucket, ...] | list[FactorBucket] | None,
    ) -> tuple[FactorBucket, ...]:
        if buckets is None:
            buckets = (
                (0.0, 0.25, 0.7, 1.5, 4.0),
                (0.25, 0.5, 0.2, 2.0, 2.0),
                (0.5, 1.0, 0.1, 2.0, 3.0),
            )

        normalized: list[FactorBucket] = []
        for index, bucket in enumerate(buckets):
            if len(bucket) != 5:
                raise ValueError(
                    "global_temporal_factor_strength_buckets entries must be "
                    "(min, max, weight, alpha, beta)."
                )
            lower, upper, weight, alpha, beta = (float(value) for value in bucket)
            if not 0.0 <= lower <= upper <= 1.0:
                raise ValueError(
                    "global_temporal_factor_strength_buckets must satisfy "
                    f"0 <= min <= max <= 1, got bucket {index}: {bucket}."
                )
            if weight < 0.0:
                raise ValueError(
                    f"global_temporal_factor_strength_buckets[{index}] weight must be "
                    "non-negative."
                )
            if alpha <= 0.0 or beta <= 0.0:
                raise ValueError(
                    f"global_temporal_factor_strength_buckets[{index}] alpha and beta "
                    "must be positive."
                )
            normalized.append((lower, upper, weight, alpha, beta))

        if not normalized:
            raise ValueError("global_temporal_factor_strength_buckets must not be empty.")
        if sum(bucket[2] for bucket in normalized) <= 0.0:
            raise ValueError(
                "global_temporal_factor_strength_buckets must contain a positive weight."
            )
        return tuple(normalized)

    @staticmethod
    def _normalize_spatial_motifs(
        spatial_motifs: str | tuple[str, ...] | list[str] | None,
    ) -> tuple[str, ...] | None:
        if spatial_motifs is None:
            return None
        if isinstance(spatial_motifs, str):
            requested = (
                SpatialMotifBank.MOTIFS
                if spatial_motifs == "all"
                else (spatial_motifs,)
            )
        else:
            requested = tuple(spatial_motifs)
            if "all" in requested:
                if len(requested) > 1:
                    raise ValueError(
                        "spatial_motifs='all' cannot be combined with explicit "
                        "motifs."
                    )
                requested = SpatialMotifBank.MOTIFS

        unknown = sorted(set(requested).difference(SpatialMotifBank.MOTIFS))
        if unknown:
            raise ValueError(
                "Unknown spatial motif(s) "
                f"{unknown}. Expected one of {SpatialMotifBank.MOTIFS} or 'all'."
            )
        if not requested:
            raise ValueError("spatial_motifs must not be empty.")
        return tuple(dict.fromkeys(requested))

    @staticmethod
    def _normalize_count_buckets(
        buckets: tuple[CountBucket, ...] | list[CountBucket] | None,
        value_range: tuple[int, int],
        name: str,
    ) -> tuple[CountBucket, ...] | None:
        if buckets is None:
            return None

        normalized: list[CountBucket] = []
        for index, bucket in enumerate(buckets):
            if len(bucket) != 3:
                raise ValueError(
                    f"{name}[{index}] must be a (min, max, weight) tuple."
                )
            lower, upper, weight = bucket
            lower = int(lower)
            upper = int(upper)
            weight = float(weight)
            if lower > upper:
                raise ValueError(
                    f"{name}[{index}] must satisfy min <= max, got {bucket}."
                )
            if weight < 0.0:
                raise ValueError(f"{name}[{index}] weight must be non-negative.")
            if upper < value_range[0] or lower > value_range[1]:
                continue
            normalized.append((lower, upper, weight))

        if not normalized:
            raise ValueError(
                f"{name} must contain at least one bucket overlapping "
                f"{value_range}."
            )
        if sum(weight for _, _, weight in normalized) <= 0.0:
            raise ValueError(f"{name} must contain at least one positive weight.")
        return tuple(normalized)

    @staticmethod
    def _sample_bucketed_integer(
        rng: np.random.Generator,
        buckets: tuple[CountBucket, ...] | None,
        lower_bound: int,
        upper_bound: int,
        name: str,
    ) -> int:
        if buckets is None:
            return int(rng.integers(lower_bound, upper_bound + 1))

        candidates: list[tuple[int, int, float]] = []
        for lower, upper, weight in buckets:
            effective_lower = max(int(lower), lower_bound)
            effective_upper = min(int(upper), upper_bound)
            if effective_lower <= effective_upper and weight > 0.0:
                candidates.append((effective_lower, effective_upper, float(weight)))

        if not candidates:
            raise ValueError(
                f"No feasible {name} bucket intersects [{lower_bound}, "
                f"{upper_bound}]."
            )

        weights = np.asarray([weight for _, _, weight in candidates], dtype=np.float64)
        weights /= weights.sum()
        bucket_index = int(rng.choice(len(candidates), p=weights))
        lower, upper, _ = candidates[bucket_index]
        return int(rng.integers(lower, upper + 1))

    @staticmethod
    def _normalize_weighted_time_values(
        values: tuple[WeightedTimeValue, ...] | list[WeightedTimeValue],
        name: str,
    ) -> tuple[WeightedTimeValue, ...]:
        normalized: list[WeightedTimeValue] = []
        seen_names: set[str] = set()
        for index, value in enumerate(values):
            if len(value) != 3:
                raise ValueError(
                    f"{name}[{index}] must be a (name, seconds, weight) tuple."
                )
            value_name, seconds, weight = str(value[0]), int(value[1]), float(value[2])
            if not value_name:
                raise ValueError(f"{name}[{index}] name must not be empty.")
            if value_name in seen_names:
                raise ValueError(f"{name} contains duplicate name {value_name!r}.")
            if seconds <= 0:
                raise ValueError(f"{name}[{index}] seconds must be positive.")
            if weight < 0.0:
                raise ValueError(f"{name}[{index}] weight must be non-negative.")
            seen_names.add(value_name)
            normalized.append((value_name, seconds, weight))
        if not normalized or sum(value[2] for value in normalized) <= 0.0:
            raise ValueError(f"{name} must contain at least one positive weight.")
        return tuple(normalized)

    @staticmethod
    def _normalize_kernel_family_weights(
        values: tuple[KernelFamilyWeight, ...] | list[KernelFamilyWeight],
    ) -> tuple[KernelFamilyWeight, ...]:
        normalized: list[KernelFamilyWeight] = []
        seen: set[str] = set()
        for index, value in enumerate(values):
            if len(value) != 2:
                raise ValueError(
                    "kernel_family_weights entries must be (kernel_family, weight) tuples."
                )
            kernel_family, weight = str(value[0]), float(value[1])
            if kernel_family not in KERNEL_FAMILIES:
                raise ValueError(
                    f"Unknown kernel family {kernel_family!r}; expected one of {KERNEL_FAMILIES}."
                )
            if kernel_family in seen:
                raise ValueError(f"Duplicate kernel family {kernel_family!r}.")
            if weight < 0.0:
                raise ValueError(
                    f"kernel_family_weights[{index}] weight must be non-negative."
                )
            seen.add(kernel_family)
            normalized.append((kernel_family, weight))
        if not normalized or sum(value[1] for value in normalized) <= 0.0:
            raise ValueError(
                "kernel_family_weights must contain at least one positive weight."
            )
        return tuple(normalized)

    @staticmethod
    def _sample_weighted_index(
        weights: list[float] | FloatArray,
        rng: np.random.Generator,
    ) -> int:
        probabilities = np.asarray(weights, dtype=np.float64)
        probabilities /= probabilities.sum()
        return int(rng.choice(len(probabilities), p=probabilities))

    def _sample_temporal_spec(self, rng: np.random.Generator) -> dict[str, Any]:
        interval_index = self._sample_weighted_index(
            [value[2] for value in self.sampling_intervals],
            rng,
        )
        interval_name, interval_seconds, interval_weight = self.sampling_intervals[
            interval_index
        ]

        feasible_periods: list[dict[str, Any]] = []
        for period_name, period_seconds, period_weight in self.period_durations:
            period_steps_float = period_seconds / interval_seconds
            period_steps = int(round(period_steps_float))
            if not np.isclose(period_steps_float, period_steps):
                continue
            if period_steps < 3 or period_weight <= 0.0:
                continue
            feasible_periods.append(
                {
                    "name": period_name,
                    "seconds": int(period_seconds),
                    "steps": period_steps,
                    "weight": float(period_weight),
                }
            )
        if not feasible_periods:
            raise ValueError(
                f"No period duration yields period_steps >= 3 for sampling "
                f"interval {interval_name!r}."
            )

        steps_per_day = SECONDS_PER_DAY / interval_seconds
        steps_per_week = SECONDS_PER_WEEK / interval_seconds
        return {
            "sampling_interval_name": interval_name,
            "sampling_interval_seconds": int(interval_seconds),
            "sampling_interval_weight": float(interval_weight),
            "steps_per_day": float(steps_per_day),
            "steps_per_week": float(steps_per_week),
            "calendar_start_offset_seconds": 0,
            "period_candidates": feasible_periods,
        }

    @staticmethod
    def _sample_period_candidate(
        temporal_spec: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        candidates = temporal_spec["period_candidates"]
        weights = [float(candidate["weight"]) for candidate in candidates]
        probabilities = np.asarray(weights, dtype=np.float64)
        probabilities /= probabilities.sum()
        return dict(candidates[int(rng.choice(len(candidates), p=probabilities))])

    def sample_task(self, seed: int | None = None) -> dict[str, Any]:
        """Run the complete prior and return one quality-checked task."""
        task_seed = (
            int(seed)
            if seed is not None
            else int(self._rng.integers(0, np.iinfo(np.int32).max))
        )

        for attempt in range(self.max_attempts):
            attempt_seed = task_seed + attempt
            rng = np.random.default_rng(attempt_seed)
            structure = self.sample_structure(rng=rng)
            global_temporal_factor = self.sample_global_temporal_factor(structure, rng)
            source_processes, process_metadata = self.sample_temporal_sources(
                structure,
                rng,
            )
            result = self.compose_spatio_temporal(
                structure=structure,
                source_processes=source_processes,
                process_metadata=process_metadata,
                rng=rng,
                seed=attempt_seed,
                global_temporal_factor=global_temporal_factor,
            )
            quality = self._quality_metrics(
                np.transpose(result["X"], (2, 0, 1)),
                allow_constant=bool(
                    result["metadata"].get("local_perturbations", {}).get("is_active", False)
                ),
            )
            if quality["is_valid"]:
                result["metadata"]["quality"] = quality
                return result

        raise RuntimeError(
            f"Could not generate a valid task after {self.max_attempts} attempts."
        )

    def sample_dataset(
        self,
        num_tasks: int,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        """Generate a list of independent tasks."""
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, np.iinfo(np.int32).max, size=num_tasks)
        return [self.sample_task(int(task_seed)) for task_seed in seeds]

    def sample_structure(
        self,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Sample task dimensions, node coordinates, DAG, and observation masking."""
        if seed is not None and rng is not None:
            raise ValueError("Pass either seed or rng, not both.")
        rng = rng or np.random.default_rng(seed)

        max_nodes_for_task = self.num_nodes_range[1]
        if self.max_node_variable_count is not None:
            max_nodes_for_task = min(
                max_nodes_for_task,
                self.max_node_variable_count // self.min_variable_num,
            )
        if max_nodes_for_task < self.num_nodes_range[0]:
            raise ValueError(
                "Cannot sample a valid task because min_nodes * "
                "min_variable_num exceeds max_node_variable_count."
            )

        num_nodes = self._sample_bucketed_integer(
            rng,
            self.node_count_buckets,
            self.num_nodes_range[0],
            max_nodes_for_task,
            "node_count_buckets",
        )
        max_variables_for_task = self.max_variable_num
        if self.max_node_variable_count is not None:
            max_variables_for_task = min(
                max_variables_for_task,
                self.max_node_variable_count // num_nodes,
            )
        variable_spec = self._sample_variable_scm(rng, max_variables_for_task)
        temporal_spec = self._sample_temporal_spec(rng)
        use_spatial_motif = (
            self._spatial_motif_bank is not None
            and self.spatial_motifs is not None
            and rng.random() >= self.generic_spatial_scm_probability
        )
        if use_spatial_motif:
            motif_name = str(rng.choice(np.asarray(self.spatial_motifs, dtype=object)))
            spatial_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            motif_instance = self._spatial_motif_bank.sample(
                motif_name,
                num_nodes,
                seed=spatial_seed,
            )
            (
                mask_probability,
                observed_nodes,
                masked_nodes,
            ) = self._sample_observation_mask(num_nodes, rng)
            num_observed_nodes = len(observed_nodes)
            return {
                "num_nodes": num_nodes,
                "num_observed_nodes": num_observed_nodes,
                **variable_spec,
                "node_variable_count": num_nodes * int(variable_spec["num_variables"]),
                "max_node_variable_count": self.max_node_variable_count,
                "sequence_length": self.sequence_length,
                "temporal_spec": temporal_spec,
                "coordinates": motif_instance.coordinates.copy(),
                "adjacency": motif_instance.adjacency.copy(),
                "spatial_delay_matrix": motif_instance.delay_matrix.copy(),
                "topological_order": self._spatial_iteration_order(motif_instance, rng),
                "observed_nodes": observed_nodes,
                "masked_nodes": masked_nodes,
                "mask_probability": mask_probability,
                "spatial_sources": motif_instance.spatial_sources.copy(),
                "sampled_spatial_source_ratio": float(len(motif_instance.spatial_sources) / num_nodes),
                "actual_spatial_source_ratio": float(len(motif_instance.spatial_sources) / num_nodes),
                "target_neighbors": 0,
                "spatial_structure_type": "motif",
                "generic_spatial_scm_probability": (
                    self.generic_spatial_scm_probability
                ),
                "spatial_motif": motif_name,
                "spatial_motif_metadata": dict(motif_instance.metadata),
                "spatial_communities": motif_instance.communities.copy(),
                "spatial_node_roles": list(motif_instance.node_roles),
                "spatial_motif_seed": spatial_seed,
            }
        coordinates = rng.uniform(0.0, 1.0, size=(num_nodes, 2))
        topological_order = rng.permutation(num_nodes).astype(np.int64)
        sampled_spatial_source_ratio = float(rng.uniform(*self.spatial_source_ratio_range))
        num_spatial_sources = int(
            np.clip(round(num_nodes * sampled_spatial_source_ratio), 1, num_nodes - 1)
        )
        spatial_sources = np.sort(topological_order[:num_spatial_sources]).astype(np.int64)

        target_k = max(
            self.min_neighbors,
            int(
                round(
                    self.neighbor_coefficient
                    * num_nodes**self.neighbor_exponent
                )
            ),
        )

        # Only edges consistent with the sampled topological order are allowed.
        # Each target receives an adaptive spatial scale based on its k-th nearest
        # topologically valid candidate parent.
        adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
        for target_position in range(num_spatial_sources, num_nodes):
            target = int(topological_order[target_position])
            candidates = topological_order[:target_position]
            distances = np.linalg.norm(
                coordinates[candidates] - coordinates[target],
                axis=1,
            )

            k_eff = min(target_k, len(candidates))
            if k_eff == 0:
                continue

            kth_distance = np.partition(distances, k_eff - 1)[k_eff - 1]
            spatial_length_scale = max(kth_distance / np.sqrt(2.0), 1e-12)
            probabilities = np.exp(-distances / spatial_length_scale)
            selected = candidates[rng.random(len(candidates)) < probabilities]

            if len(selected) == 0:
                selected = candidates[np.argsort(distances)[:1]]
            adjacency[selected, target] = True

        (
            mask_probability,
            observed_nodes,
            masked_nodes,
        ) = self._sample_observation_mask(num_nodes, rng)
        num_observed_nodes = len(observed_nodes)

        return {
            "num_nodes": num_nodes,
            "num_observed_nodes": num_observed_nodes,
            **variable_spec,
            "node_variable_count": num_nodes * int(variable_spec["num_variables"]),
            "max_node_variable_count": self.max_node_variable_count,
            "sequence_length": self.sequence_length,
            "temporal_spec": temporal_spec,
            "coordinates": coordinates,
            "adjacency": adjacency,
            "spatial_delay_matrix": None,
            "topological_order": topological_order,
            "observed_nodes": np.sort(observed_nodes),
            "masked_nodes": np.sort(masked_nodes),
            "mask_probability": mask_probability,
            "spatial_sources": spatial_sources,
            "sampled_spatial_source_ratio": sampled_spatial_source_ratio,
            "actual_spatial_source_ratio": num_spatial_sources / num_nodes,
            "target_neighbors": target_k,
            "spatial_structure_type": "generic_scm",
            "generic_spatial_scm_probability": (
                self.generic_spatial_scm_probability
            ),
        }

    def _sample_observation_mask(
        self,
        num_nodes: int,
        rng: np.random.Generator,
    ) -> tuple[float, IntArray, IntArray]:
        mask_probability = float(rng.uniform(0.0, self.max_masked_ratio))
        masked_nodes = np.flatnonzero(
            rng.random(num_nodes) < mask_probability
        ).astype(np.int64)
        if len(masked_nodes) == num_nodes:
            masked_nodes = masked_nodes[1:]
        masked_nodes = np.sort(masked_nodes)
        observed_nodes = np.setdiff1d(
            np.arange(num_nodes),
            masked_nodes,
        ).astype(np.int64)
        return mask_probability, observed_nodes, masked_nodes

    def _spatial_iteration_order(
        self,
        motif_instance: Any,
        rng: np.random.Generator,
    ) -> IntArray:
        adjacency = np.asarray(motif_instance.adjacency, dtype=bool)
        num_nodes = int(adjacency.shape[0])
        spatial_sources = np.sort(np.unique(motif_instance.spatial_sources).astype(np.int64))
        order: list[int] = [
            int(node) for node in spatial_sources if 0 <= int(node) < num_nodes
        ]
        seen = set(order)
        frontier = list(order)
        while frontier:
            next_frontier: list[int] = []
            for source in frontier:
                children = np.flatnonzero(adjacency[source])
                for child in children:
                    child_value = int(child)
                    if child_value in seen:
                        continue
                    seen.add(child_value)
                    next_frontier.append(child_value)
            next_frontier = sorted(set(next_frontier))
            order.extend(next_frontier)
            frontier = next_frontier

        remainder = [
            node
            for node in rng.permutation(num_nodes).astype(int).tolist()
            if node not in seen
        ]
        order.extend(remainder)
        return np.asarray(order, dtype=np.int64)

    def _sample_variable_scm(
        self,
        rng: np.random.Generator,
        max_variables_for_task: int | None = None,
    ) -> dict[str, Any]:
        """Sample a coordinate-free DAG shared by every station."""
        effective_max_variable_num = self.max_variable_num
        if max_variables_for_task is not None:
            effective_max_variable_num = min(
                effective_max_variable_num,
                max_variables_for_task,
            )
        if effective_max_variable_num < self.min_variable_num:
            raise ValueError(
                "Cannot sample a valid task because num_nodes * "
                "min_variable_num exceeds max_node_variable_count."
            )

        if self.min_variable_num == effective_max_variable_num == 1:
            return {
                "num_variables": 1,
                "variable_adjacency": np.zeros((1, 1), dtype=bool),
                "variable_topological_order": np.asarray([0], dtype=np.int64),
                "root_variables": np.asarray([0], dtype=np.int64),
                "sampled_root_variable_ratio": 1.0,
                "actual_root_variable_ratio": 1.0,
            }

        num_variables = self._sample_bucketed_integer(
            rng,
            self.variable_count_buckets,
            self.min_variable_num,
            effective_max_variable_num,
            "variable_count_buckets",
        )
        if num_variables == 1:
            return {
                "num_variables": 1,
                "variable_adjacency": np.zeros((1, 1), dtype=bool),
                "variable_topological_order": np.asarray([0], dtype=np.int64),
                "root_variables": np.asarray([0], dtype=np.int64),
                "sampled_root_variable_ratio": 1.0,
                "actual_root_variable_ratio": 1.0,
            }

        topological_order = rng.permutation(num_variables).astype(np.int64)
        sampled_root_variable_ratio = float(
            rng.uniform(*self.root_variable_ratio_range)
        )
        num_roots = int(
            np.clip(
                round(num_variables * sampled_root_variable_ratio),
                1,
                num_variables - 1,
            )
        )
        root_variables = np.sort(topological_order[:num_roots]).astype(np.int64)
        adjacency = np.zeros((num_variables, num_variables), dtype=bool)

        target_k = max(
            1,
            self.min_neighbors,
            int(
                round(
                    self.neighbor_coefficient
                    * num_variables**self.neighbor_exponent
                )
            ),
        )
        for target_position in range(num_roots, num_variables):
            target = int(topological_order[target_position])
            candidates = topological_order[:target_position]
            num_parents = min(target_k, len(candidates))
            selected = rng.choice(
                candidates,
                size=num_parents,
                replace=False,
            )
            adjacency[selected, target] = True

        return {
            "num_variables": num_variables,
            "variable_adjacency": adjacency,
            "variable_topological_order": topological_order,
            "root_variables": root_variables,
            "sampled_root_variable_ratio": sampled_root_variable_ratio,
            "actual_root_variable_ratio": num_roots / num_variables,
        }

    def sample_temporal_sources(
        self,
        structure: dict[str, Any],
        rng: np.random.Generator,
    ) -> tuple[dict[tuple[int, int], FloatArray], dict[tuple[int, int], Any]]:
        """Draw one temporal source process for every pair in ``R_s × R_c``."""
        total_length = int(structure["sequence_length"]) + self.burn_in
        time = np.linspace(0.0, 1.0, total_length)[:, None]
        series: dict[tuple[int, int], FloatArray] = {}
        metadata: dict[tuple[int, int], Any] = {}
        for variable_value in structure["root_variables"]:
            variable = int(variable_value)
            for node_value in structure["spatial_sources"]:
                node = int(node_value)
                kernel = self._sample_composite_kernel(
                    total_length,
                    rng,
                    structure["temporal_spec"],
                )
                if isinstance(kernel, PeriodicTransitionProcess):
                    values, kernel_expression = kernel.sample_series(
                        total_length,
                        rng,
                    )
                else:
                    while True:
                        random_seed = int(rng.integers(0, np.iinfo(np.int32).max))
                        try:
                            values = GaussianProcessRegressor(kernel=kernel).sample_y(
                                time,
                                n_samples=1,
                                random_state=random_seed,
                            )[:, 0]
                        except np.linalg.LinAlgError:
                            continue
                        break
                    values = self._standardize_vector(values)
                    kernel_expression = str(kernel)
                amplitude = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
                offset = float(rng.normal(0.0, 0.5))
                source_signal = amplitude * values + offset
                series[(variable, node)] = source_signal
                metadata[(variable, node)] = kernel_expression

        return series, metadata

    def sample_global_temporal_factor(
        self,
        structure: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Sample a task-level global temporal factor without changing the SCM."""
        total_length = int(structure["sequence_length"]) + self.burn_in
        num_nodes = int(structure["num_nodes"])
        num_variables = int(structure["num_variables"])
        is_active = bool(rng.random() < self.global_temporal_factor_presence_prob)
        if not is_active:
            return {
                "is_active": False,
                "strength": 0.0,
                "local_scale": 1.0,
                "metadata": {
                    "is_active": False,
                    "presence_prob": self.global_temporal_factor_presence_prob,
                    "strength": 0.0,
                },
            }

        strength, bucket_metadata = self._sample_bucketed_beta_strength(rng)
        base_series, global_process_metadata = self._sample_global_processes(
            total_length,
            num_variables,
            rng,
            structure["temporal_spec"],
        )
        spatial_profile = self._sample_global_spatial_profile(structure, rng)
        node_loading = spatial_profile["node_loading"]
        variable_loading = self._sample_global_variable_loading(num_variables, rng)
        node_delays = self._sample_global_node_delays(
            num_nodes,
            rng,
            spatial_profile.get("normalized_projection"),
        )
        local_scale = max(0.0, 1.0 - strength)

        return {
            "is_active": True,
            "strength": strength,
            "local_scale": local_scale,
            "base_series": base_series,
            "node_loading": node_loading,
            "variable_loading": variable_loading,
            "node_delays": node_delays,
            "spatial_direction": spatial_profile["direction"],
            "normalized_projection": spatial_profile["normalized_projection"],
            "coordinate_multiplier": spatial_profile["coordinate_multiplier"],
            "metadata": {
                "is_active": True,
                "presence_prob": self.global_temporal_factor_presence_prob,
                "strength": strength,
                "local_scale": local_scale,
                "strength_bucket": bucket_metadata,
                "num_global_processes": num_variables,
                "kernels": global_process_metadata,
                "spatial_direction": spatial_profile["direction"].tolist(),
                "normalized_projection": spatial_profile[
                    "normalized_projection"
                ].tolist(),
                "coordinate_multiplier": spatial_profile[
                    "coordinate_multiplier"
                ].tolist(),
                "node_delay_max": int(node_delays.max()) if len(node_delays) else 0,
                "node_delay_mean": (
                    float(node_delays.mean()) if len(node_delays) else 0.0
                ),
                "node_delay_zero_fraction": (
                    float(np.mean(node_delays == 0)) if len(node_delays) else 0.0
                ),
                "node_loading_mean": (
                    float(node_loading.mean()) if len(node_loading) else 0.0
                ),
                "node_loading_std": (
                    float(node_loading.std()) if len(node_loading) else 0.0
                ),
                "variable_loading": variable_loading.tolist(),
            },
        }

    def compose_spatio_temporal(
        self,
        structure: dict[str, Any],
        source_processes: dict[tuple[int, int], FloatArray],
        process_metadata: dict[tuple[int, int], str],
        rng: np.random.Generator,
        seed: int,
        global_temporal_factor: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compose spatial, cross-variable, global, and observation mechanisms."""
        num_nodes = int(structure["num_nodes"])
        num_variables = int(structure["num_variables"])
        sequence_length = int(structure["sequence_length"])
        total_length = sequence_length + self.burn_in
        adjacency = structure["adjacency"]
        coordinates = structure["coordinates"]
        observed_nodes = structure["observed_nodes"]
        spatial_sources = structure["spatial_sources"]
        variable_adjacency = structure["variable_adjacency"]
        root_variables = structure["root_variables"]

        spatial_delays = structure.get("spatial_delay_matrix")
        if spatial_delays is None:
            spatial_delays = self._sample_delays(adjacency, coordinates, rng)
        else:
            spatial_delays = np.asarray(spatial_delays, dtype=np.int64).copy()
        spatial_weights = np.zeros(adjacency.shape, dtype=np.float64)
        spatial_edges = np.argwhere(adjacency)
        if len(spatial_edges):
            magnitudes = rng.uniform(
                *self.edge_weight_range,
                size=len(spatial_edges),
            )
            spatial_weights[
                spatial_edges[:, 0],
                spatial_edges[:, 1],
            ] = magnitudes
        local_history_lengths = rng.integers(
            0,
            self.max_history_length + 1,
            size=(num_variables, num_nodes),
            dtype=np.int64,
        )
        spatial_mixing_coefficients = rng.uniform(
            *self.mixing_coefficient_range, size=num_variables
        )
        if num_variables == 1:
            variable_mixing_coefficients = np.zeros(1, dtype=np.float64)
        else:
            variable_mixing_coefficients = rng.uniform(
                *self.mixing_coefficient_range, size=num_variables
            )
            variable_mixing_coefficients[root_variables] = 0.0

        full = np.zeros((total_length, num_nodes, num_variables), dtype=np.float64)
        for (variable, node), values in source_processes.items():
            full[:, node, variable] = values

        spatial_source_set = set(spatial_sources.tolist())
        root_variable_set = set(root_variables.tolist())
        # Stage 1: every root variable independently follows the spatial SCM.
        for variable in root_variables:
            variable = int(variable)
            mixing_coefficient = float(spatial_mixing_coefficients[variable])
            history_coefficient = 1.0 - mixing_coefficient
            for time_index in range(total_length):
                for node_value in structure["topological_order"]:
                    node = int(node_value)
                    if node in spatial_source_set:
                        continue

                    parent_signal = 0.0
                    weight_scale = 0.0
                    for parent in np.flatnonzero(adjacency[:, node]):
                        source_time = time_index - int(spatial_delays[parent, node])
                        edge_weight = float(spatial_weights[parent, node])
                        if source_time >= 0:
                            parent_signal += (
                                edge_weight
                                * float(full[source_time, parent, variable])
                            )
                        weight_scale += abs(edge_weight)
                    if weight_scale > 0.0:
                        parent_signal /= weight_scale
                    history_signal = self._local_history_signal(
                        full[:, node, variable],
                        time_index,
                        int(local_history_lengths[variable, node]),
                    )
                    local_signal = (
                        mixing_coefficient * parent_signal
                        + history_coefficient * history_signal
                    )
                    full[time_index, node, variable] = (
                        local_signal
                        + rng.normal(0.0, self.noise_scale)
                    )

        # Stage 2: child variables are generated from their same-station parents.
        variable_delays = np.full(
            (num_variables, num_variables), -1, dtype=np.int64
        )
        variable_weights = np.zeros(
            (num_variables, num_variables), dtype=np.float64
        )
        for source, target in np.argwhere(variable_adjacency):
            variable_delays[source, target] = int(
                rng.integers(0, self.max_delay + 1)
            )
            magnitude = float(rng.uniform(*self.edge_weight_range))
            variable_weights[source, target] = (
                -magnitude if rng.random() < 0.25 else magnitude
            )

        for variable_value in structure["variable_topological_order"]:
            variable = int(variable_value)
            if variable in root_variable_set:
                continue
            parents = np.flatnonzero(variable_adjacency[:, variable])
            mixing_coefficient = float(variable_mixing_coefficients[variable])
            history_coefficient = 1.0 - mixing_coefficient
            edge_weights = variable_weights[parents, variable]
            weight_scale = float(np.abs(edge_weights).sum())

            for time_index in range(total_length):
                parent_signal = np.zeros(num_nodes, dtype=np.float64)
                for parent, edge_weight in zip(parents, edge_weights):
                    source_time = time_index - int(
                        variable_delays[parent, variable]
                    )
                    if source_time >= 0:
                        parent_signal += (
                            float(edge_weight) * full[source_time, :, parent]
                        )
                if weight_scale > 0.0:
                    parent_signal /= weight_scale
                for node in range(num_nodes):
                    history_signal = self._local_history_signal(
                        full[:, node, variable],
                        time_index,
                        int(local_history_lengths[variable, node]),
                    )
                    local_signal = (
                        mixing_coefficient * parent_signal[node]
                        + history_coefficient * history_signal
                    )
                    full[time_index, node, variable] = (
                        local_signal
                        + rng.normal(0.0, self.noise_scale)
                    )

        local_process = self._standardize_columns(full[self.burn_in :])
        full = local_process.copy()
        if self._has_global_temporal_factor(global_temporal_factor):
            local_scale = self._global_temporal_factor_local_scale(
                global_temporal_factor
            )
            for variable in range(num_variables):
                for node in range(num_nodes):
                    global_component = self._global_temporal_factor_series(
                        global_temporal_factor,
                        node,
                        variable,
                        total_length,
                    )[self.burn_in :]
                    full[:, node, variable] = (
                        local_scale * local_process[:, node, variable]
                        + global_component
                    )
        local_perturbations = self._sample_local_perturbations(num_nodes, num_variables, rng)
        if bool(local_perturbations["is_active"]):
            full = self._apply_local_perturbations(full, local_perturbations, rng)
        observed_clean = full[:, observed_nodes]
        observed = observed_clean + rng.normal(
            0.0, self.observation_noise_scale, size=observed_clean.shape
        )
        if bool(local_perturbations["is_active"]):
            observed = self._preserve_observed_local_perturbations(
                observed,
                observed_clean,
                observed_nodes,
                local_perturbations,
            )
        observation_mask = np.ones(num_nodes, dtype=bool)
        observation_mask[structure["masked_nodes"]] = False
        temporal_spec = dict(structure["temporal_spec"])

        edges = [
            {
                "source": int(source),
                "target": int(target),
                "weight": float(spatial_weights[source, target]),
                "delay": int(spatial_delays[source, target]),
            }
            for source, target in np.argwhere(adjacency)
        ]

        if num_variables == 1:
            temporal_source_metadata = {
                str(node): expression
                for (_, node), expression in process_metadata.items()
            }
            mechanism_metadata = {
                "type": "shared_linear",
                "parent_aggregation": "weighted_mean",
                "local_history_aggregation": "mean",
                "mixing_coefficient": float(spatial_mixing_coefficients[0]),
                "history_coefficient": float(1.0 - spatial_mixing_coefficients[0]),
                "noise_scale": self.noise_scale,
            }
            local_history_metadata = {
                str(node): int(local_history_lengths[0, node])
                for node in range(num_nodes)
                if node not in spatial_source_set
            }
        else:
            temporal_source_metadata = {
                f"{variable}:{node}": expression
                for (variable, node), expression in process_metadata.items()
            }
            mechanism_metadata = {
                "type": "two_stage_spatial_variable_scm",
                "parent_aggregation": "weighted_mean",
                "local_history_aggregation": "mean",
                "spatial_mixing_coefficients": spatial_mixing_coefficients.tolist(),
                "variable_mixing_coefficients": variable_mixing_coefficients.tolist(),
                "noise_scale": self.noise_scale,
            }
            local_history_metadata = {
                str(variable): local_history_lengths[variable].tolist()
                for variable in range(num_variables)
            }

        metadata = {
            "seed": seed,
            "num_nodes": num_nodes,
            "num_observed_nodes": int(structure["num_observed_nodes"]),
            "num_variables": num_variables,
            "node_variable_count": int(structure["node_variable_count"]),
            "max_node_variable_count": structure["max_node_variable_count"],
            "sequence_length": sequence_length,
            "observed_nodes": observed_nodes.tolist(),
            "masked_nodes": structure["masked_nodes"].tolist(),
            "mask_probability": float(structure["mask_probability"]),
            "masked_fraction": float(
                len(structure["masked_nodes"]) / max(num_nodes, 1)
            ),
            "spatial_sources": spatial_sources.tolist(),
            "sampled_spatial_source_ratio": float(structure["sampled_spatial_source_ratio"]),
            "actual_spatial_source_ratio": float(structure["actual_spatial_source_ratio"]),
            "spatial_topological_order": structure["topological_order"].tolist(),
            "target_neighbors": int(structure["target_neighbors"]),
            "spatial_structure_type": structure["spatial_structure_type"],
            "generic_spatial_scm_probability": float(
                structure["generic_spatial_scm_probability"]
            ),
            "spatial_edges": edges,
            "temporal_source_processes": temporal_source_metadata,
            "mechanism": mechanism_metadata,
            "local_history_lengths": local_history_metadata,
            "variable_topological_order": structure[
                "variable_topological_order"
            ].tolist(),
            "root_variables": root_variables.tolist(),
            "sampled_root_variable_ratio": float(
                structure["sampled_root_variable_ratio"]
            ),
            "actual_root_variable_ratio": float(
                structure["actual_root_variable_ratio"]
            ),
            "variable_edges": [
                {
                    "source": int(source),
                    "target": int(target),
                    "delay": int(variable_delays[source, target]),
                    "weight": float(variable_weights[source, target]),
                }
                for source, target in np.argwhere(variable_adjacency)
            ],
            "global_temporal_factor": self._global_temporal_factor_metadata(global_temporal_factor),
            "local_perturbations": local_perturbations,
            "temporal_spec": temporal_spec,
        }
        if "spatial_motif" in structure:
            metadata["spatial_motif"] = structure["spatial_motif"]
            metadata["spatial_motif_metadata"] = structure["spatial_motif_metadata"]
            metadata["spatial_motif_seed"] = int(structure["spatial_motif_seed"])
            metadata["spatial_communities"] = structure["spatial_communities"].tolist()
            metadata["spatial_node_roles"] = list(structure["spatial_node_roles"])

        return {
            "X": np.transpose(observed, (1, 2, 0)),
            "X_complete": np.transpose(full, (1, 2, 0)),
            "observation_mask": observation_mask,
            "node_coordinates": coordinates[observed_nodes],
            "complete_node_coordinates": coordinates.copy(),
            "spatial_adjacency": adjacency[
                np.ix_(observed_nodes, observed_nodes)
            ].copy(),
            "complete_spatial_adjacency": adjacency.copy(),
            "spatial_delay_matrix": spatial_delays,
            "spatial_weight_matrix": spatial_weights,
            "variable_adjacency": variable_adjacency.copy(),
            "variable_delay_matrix": variable_delays,
            "variable_weight_matrix": variable_weights,
            "metadata": metadata,
        }

    def _sample_composite_kernel(
        self,
        total_length: int,
        rng: np.random.Generator,
        temporal_spec: dict[str, Any],
    ) -> Kernel:
        primary_family = self._sample_kernel_family(rng)
        if primary_family == "periodic_transition":
            return self._sample_base_kernel(
                primary_family,
                total_length,
                temporal_spec,
                rng,
            )

        num_kernels = int(rng.integers(1, self.max_kernels + 1))
        kernel = self._sample_base_kernel(
            primary_family,
            total_length,
            temporal_spec,
            rng,
        )
        for _ in range(1, num_kernels):
            next_family = self._sample_kernel_family(rng, exclude={"periodic_transition"})
            next_kernel = self._sample_base_kernel(
                next_family,
                total_length,
                temporal_spec,
                rng,
            )
            kernel = kernel + next_kernel if rng.random() < 0.5 else kernel * next_kernel
        return kernel

    def _sample_kernel_family(
        self,
        rng: np.random.Generator,
        exclude: set[str] | None = None,
    ) -> str:
        excluded = exclude or set()
        candidates = [
            (kernel_family, weight)
            for kernel_family, weight in self.kernel_family_weights
            if kernel_family not in excluded and weight > 0.0
        ]
        if not candidates:
            raise ValueError("No positive kernel family remains after exclusions.")
        index = self._sample_weighted_index(
            [weight for _, weight in candidates],
            rng,
        )
        return candidates[index][0]

    def _sample_base_kernel(
        self,
        kernel_family: str,
        total_length: int,
        temporal_spec: dict[str, Any],
        rng: np.random.Generator,
    ) -> Kernel:
        if kernel_family == "periodic":
            period = self._sample_period_candidate(temporal_spec, rng)
            normalized_period = period["steps"] / max(total_length - 1, 1)
            return ExpSineSquared(periodicity=normalized_period)
        if kernel_family == "periodic_transition":
            return self._sample_periodic_transition_kernel(total_length, temporal_spec, rng)
        if kernel_family == "rbf":
            return RBF(length_scale=float(rng.choice((0.1, 1.0, 10.0))))
        if kernel_family == "rational_quadratic":
            return RationalQuadratic(alpha=float(rng.choice((0.1, 1.0, 10.0))))
        if kernel_family == "linear":
            return DotProduct(sigma_0=float(rng.choice((0.0, 1.0, 10.0))))
        if kernel_family == "white":
            return WhiteKernel(noise_level=float(rng.choice((0.2, 5.0))))
        if kernel_family == "constant":
            return ConstantKernel()
        raise ValueError(f"Unsupported kernel family {kernel_family!r}.")

    def _sample_periodic_transition_kernel(
        self,
        total_length: int,
        temporal_spec: dict[str, Any],
        rng: np.random.Generator,
    ) -> PeriodicTransitionProcess:
        period = self._sample_period_candidate(temporal_spec, rng)
        period_steps = int(period["steps"])
        period_scale = period_steps / 288.0
        profiles = (
            ("speed_like", 8.0, 56.0, 0.76, 0.020, 0.52, 0.050, 0.040),
            ("speed_like", 24.0, 82.0, 0.70, 0.014, 0.42, 0.045, 0.055),
            ("flow_like", 8.0, 158.0, 1.10, 0.012, 0.34, 0.070, 0.055),
            ("flow_like", 22.0, 172.0, 1.00, 0.008, 0.28, 0.060, 0.070),
            ("occupancy_like", 7.0, 140.0, 0.88, 0.014, 0.30, 0.055, 0.050),
            ("occupancy_like", 20.0, 160.0, 0.78, 0.010, 0.24, 0.050, 0.065),
        )
        profile = profiles[int(rng.integers(0, len(profiles)))]
        (
            mode,
            transition_width,
            plateau_duration,
            depth,
            event_probability,
            event_scale,
            noise_scale,
            residual_scale,
        ) = profile
        weekly_period_steps = max(3, int(round(temporal_spec["steps_per_week"])))
        return PeriodicTransitionProcess(
            mode=mode,
            period_steps=period_steps,
            weekly_period_steps=weekly_period_steps,
            transition_width=max(transition_width * period_scale, 1e-3),
            plateau_duration=max(plateau_duration * period_scale, 1e-3),
            depth=depth,
            event_probability=event_probability,
            event_scale=event_scale,
            noise_scale=noise_scale,
            residual_scale=residual_scale,
            total_length=total_length,
            sampling_interval_seconds=int(
                temporal_spec["sampling_interval_seconds"]
            ),
            period_name=str(period["name"]),
            period_seconds=int(period["seconds"]),
        )

    def _sample_bucketed_beta_strength(
        self,
        rng: np.random.Generator,
    ) -> tuple[float, dict[str, float]]:
        weights = np.asarray(
            [bucket[2] for bucket in self.global_temporal_factor_strength_buckets],
            dtype=np.float64,
        )
        weights /= weights.sum()
        index = int(rng.choice(len(self.global_temporal_factor_strength_buckets), p=weights))
        lower, upper, probability, alpha, beta = self.global_temporal_factor_strength_buckets[
            index
        ]
        value = float(lower + (upper - lower) * rng.beta(alpha, beta))
        return value, {
            "index": float(index),
            "min": float(lower),
            "max": float(upper),
            "probability": float(probability),
            "alpha": float(alpha),
            "beta": float(beta),
        }

    def _sample_global_processes(
        self,
        total_length: int,
        num_variables: int,
        rng: np.random.Generator,
        temporal_spec: dict[str, Any],
    ) -> tuple[FloatArray, list[str]]:
        time = np.linspace(0.0, 1.0, total_length)[:, None]
        global_processes = np.zeros((total_length, num_variables), dtype=np.float64)
        kernels: list[str] = []

        for variable in range(num_variables):
            while True:
                kernel = self._sample_composite_kernel(
                    total_length,
                    rng,
                    temporal_spec,
                )
                random_seed = int(rng.integers(0, np.iinfo(np.int32).max))
                try:
                    values = GaussianProcessRegressor(kernel=kernel).sample_y(
                        time,
                        n_samples=1,
                        random_state=random_seed,
                    )[:, 0]
                except np.linalg.LinAlgError:
                    continue
                break
            global_processes[:, variable] = self._standardize_vector(values)
            kernels.append(str(kernel))

        return global_processes, kernels

    def _sample_global_spatial_profile(
        self,
        structure: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, FloatArray | list[str]]:
        coordinates = np.asarray(structure["coordinates"], dtype=np.float64)
        num_nodes = int(coordinates.shape[0])
        if num_nodes == 0:
            return {
                "direction": np.asarray([1.0, 0.0], dtype=np.float64),
                "normalized_projection": np.asarray([], dtype=np.float64),
                "coordinate_multiplier": np.asarray([], dtype=np.float64),
                "node_loading": np.asarray([], dtype=np.float64),
            }

        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction) + 1e-12
        projection = coordinates @ direction
        projection_std = projection.std()
        if projection_std < 1e-8:
            normalized_projection = np.zeros(num_nodes, dtype=np.float64)
            coordinate_multiplier = np.ones(num_nodes, dtype=np.float64)
        else:
            normalized_projection = (projection - projection.mean()) / projection_std
            coordinate_multiplier = np.exp(
                0.18 * np.clip(normalized_projection, -2.5, 2.5)
            )

        role_multiplier = np.ones(num_nodes, dtype=np.float64)
        roles = structure.get("spatial_node_roles")
        if roles is not None:
            for node, role in enumerate(roles):
                role_text = str(role)
                if any(
                    token in role_text
                    for token in ("hub", "source", "entry", "emission", "arterial")
                ):
                    role_multiplier[node] = float(rng.uniform(1.05, 1.35))
                elif any(token in role_text for token in ("confluence", "outlet")):
                    role_multiplier[node] = float(rng.uniform(0.95, 1.25))
                else:
                    role_multiplier[node] = float(rng.uniform(0.85, 1.15))

        local_jitter = np.exp(rng.normal(0.0, 0.12, size=num_nodes))
        loading = coordinate_multiplier * role_multiplier * local_jitter
        rms = float(np.sqrt(np.mean(loading**2)))
        return {
            "direction": direction.astype(np.float64),
            "normalized_projection": normalized_projection.astype(np.float64),
            "coordinate_multiplier": coordinate_multiplier.astype(np.float64),
            "node_loading": loading / max(rms, 1e-8),
        }

    @staticmethod
    def _sample_global_variable_loading(
        num_variables: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        loading = np.exp(rng.normal(0.0, 0.22, size=num_variables))
        signs = np.where(rng.random(num_variables) < 0.12, -1.0, 1.0)
        loading = loading * signs
        rms = float(np.sqrt(np.mean(loading**2)))
        return loading / max(rms, 1e-8)

    def _sample_global_node_delays(
        self,
        num_nodes: int,
        rng: np.random.Generator,
        normalized_projection: FloatArray | None = None,
    ) -> IntArray:
        if self.max_delay == 0 or num_nodes == 0:
            return np.zeros(num_nodes, dtype=np.int64)
        delay_cap = max(1, min(self.max_delay, int(round(self.max_delay * 0.35))))
        if normalized_projection is None or len(normalized_projection) != num_nodes:
            projection_rank = rng.random(num_nodes)
        else:
            projection = np.asarray(normalized_projection, dtype=np.float64)
            span = float(projection.max() - projection.min())
            if span < 1e-8:
                projection_rank = np.full(num_nodes, 0.5, dtype=np.float64)
            else:
                projection_rank = (projection - projection.min()) / span

        delay_tendency = 1.0 - projection_rank
        jitter = rng.normal(0.0, 0.18, size=num_nodes)
        nonzero_delays = np.rint(1.0 + delay_tendency * (delay_cap - 1) + jitter)
        delays = np.clip(nonzero_delays, 1, delay_cap).astype(np.int64)

        zero_fraction = float(rng.uniform(0.3, 0.6))
        zero_count = int(round(num_nodes * zero_fraction))
        if zero_count > 0:
            zero_weights = np.exp(1.1 * projection_rank)
            zero_weights /= zero_weights.sum()
            zero_nodes = rng.choice(
                num_nodes,
                size=min(zero_count, num_nodes),
                replace=False,
                p=zero_weights,
            )
            delays[zero_nodes] = 0
        return delays

    @staticmethod
    def _global_temporal_factor_local_scale(global_temporal_factor: dict[str, Any] | None) -> float:
        if not global_temporal_factor or not bool(global_temporal_factor.get("is_active", False)):
            return 1.0
        return float(global_temporal_factor.get("local_scale", 1.0))

    @staticmethod
    def _has_global_temporal_factor(global_temporal_factor: dict[str, Any] | None) -> bool:
        return bool(global_temporal_factor and global_temporal_factor.get("is_active", False))

    @staticmethod
    def _global_temporal_factor_metadata(
        global_temporal_factor: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not global_temporal_factor:
            return {
                "is_active": False,
                "strength": 0.0,
            }
        return dict(global_temporal_factor.get("metadata", {}))

    @staticmethod
    def _global_temporal_factor_series(
        global_temporal_factor: dict[str, Any] | None,
        node: int,
        variable: int,
        total_length: int,
    ) -> FloatArray:
        if not global_temporal_factor or not bool(global_temporal_factor.get("is_active", False)):
            return np.zeros(total_length, dtype=np.float64)

        base_series = HiSTPrior._global_temporal_factor_base_series(
            global_temporal_factor,
            variable,
        )
        node_loading = np.asarray(global_temporal_factor["node_loading"], dtype=np.float64)
        variable_loading = np.asarray(
            global_temporal_factor["variable_loading"], dtype=np.float64
        )
        node_delays = np.asarray(global_temporal_factor["node_delays"], dtype=np.int64)
        strength = float(global_temporal_factor["strength"])
        delay = int(node_delays[node])
        shifted = np.zeros(total_length, dtype=np.float64)
        if delay <= 0:
            shifted[:] = base_series[:total_length]
        elif delay < total_length:
            shifted[delay:] = base_series[: total_length - delay]
        return (
            strength
            * float(node_loading[node])
            * float(variable_loading[variable])
            * shifted
        )

    @staticmethod
    def _global_temporal_factor_base_series(
        global_temporal_factor: dict[str, Any],
        variable: int,
    ) -> FloatArray:
        base_series = np.asarray(global_temporal_factor["base_series"], dtype=np.float64)
        if base_series.ndim == 1:
            return base_series
        return base_series[:, variable]

    def _sample_delays(
        self,
        adjacency: NDArray[np.bool_],
        coordinates: FloatArray,
        rng: np.random.Generator,
    ) -> IntArray:
        delays = np.full(adjacency.shape, -1, dtype=np.int64)
        for source, target in np.argwhere(adjacency):
            if self.max_delay == 0 or rng.random() < 0.2:
                delay = 0
            else:
                distance = np.linalg.norm(coordinates[source] - coordinates[target])
                mean_delay = 1.0 + distance * max(self.max_delay / 2.0, 1.0)
                delay = int(np.clip(rng.poisson(mean_delay), 1, self.max_delay))
            delays[source, target] = delay
        return delays

    def _sample_local_perturbations(
        self,
        num_nodes: int,
        num_variables: int,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        series_probability, probability_metadata = (
            self._sample_local_perturbation_series_probability(rng)
        )
        total_series = int(num_nodes * num_variables)
        target_count = int(round(series_probability * total_series))
        target_count = int(np.clip(target_count, 0, total_series))
        is_active = target_count > 0
        metadata: dict[str, Any] = {
            "is_active": is_active,
            "series_probability": series_probability,
            "probability_source": probability_metadata,
            "num_series_total": total_series,
            "num_series_affected": target_count,
            "affected_fraction": (
                float(target_count / total_series) if total_series else 0.0
            ),
        }
        if not is_active:
            return metadata

        perturbed_indices = rng.choice(total_series, size=target_count, replace=False)
        regime_types = rng.choice(
            np.asarray(LOCAL_PERTURBATION_TYPES, dtype=object),
            size=target_count,
        )
        affected_series: list[dict[str, int | str]] = []
        type_counts = {regime_type: 0 for regime_type in LOCAL_PERTURBATION_TYPES}
        for perturbed_index, regime_type_value in zip(perturbed_indices, regime_types):
            perturbed_index = int(perturbed_index)
            regime_type = str(regime_type_value)
            node = perturbed_index // num_variables
            variable = perturbed_index % num_variables
            affected_series.append(
                {
                    "node": int(node),
                    "variable": int(variable),
                    "type": regime_type,
                }
            )
            type_counts[regime_type] += 1

        affected_nodes = sorted({int(item["node"]) for item in affected_series})
        affected_variables = sorted(
            {int(item["variable"]) for item in affected_series}
        )

        metadata.update(
            {
                "affected_series": affected_series,
                "affected_nodes": affected_nodes,
                "affected_variables": affected_variables,
                "type_counts": type_counts,
            }
        )
        return metadata

    def _sample_local_perturbation_series_probability(
        self,
        rng: np.random.Generator,
    ) -> tuple[float, dict[str, Any]]:
        buckets = self.local_perturbations_prob_buckets
        if buckets is None:
            return self.local_perturbations_prob, {
                "type": "fixed",
                "value": self.local_perturbations_prob,
            }

        weights = np.asarray([bucket[2] for bucket in buckets], dtype=np.float64)
        weights /= weights.sum()
        index = int(rng.choice(len(buckets), p=weights))
        lower, upper, weight = buckets[index]
        if lower == upper:
            value = float(lower)
        else:
            value = float(rng.uniform(lower, upper))
        return value, {
            "type": "bucket",
            "index": index,
            "min": float(lower),
            "max": float(upper),
            "weight": float(weight),
        }

    def _apply_local_perturbations(
        self,
        full: FloatArray,
        metadata: dict[str, Any],
        rng: np.random.Generator,
    ) -> FloatArray:
        output = full.copy()
        affected_series = metadata.get("affected_series", [])
        if not affected_series:
            return output

        length = output.shape[0]
        for series in affected_series:
            node = int(series["node"])
            variable = int(series["variable"])
            perturbation_type = str(series["type"])
            if perturbation_type == "zero":
                output[:, node, variable] = 0.0
            elif perturbation_type == "low_amplitude":
                output[:, node, variable] = rng.normal(
                    0.0,
                    self.perturbation_noise_scale,
                    size=length,
                )
            else:
                raise ValueError(
                    f"Unknown local perturbation type {perturbation_type!r}."
                )

        metadata["noise_scale"] = self.perturbation_noise_scale
        return output

    @staticmethod
    def _preserve_observed_local_perturbations(
        observed: FloatArray,
        observed_clean: FloatArray,
        observed_nodes: IntArray,
        metadata: dict[str, Any],
    ) -> FloatArray:
        restored = observed.copy()
        observed_positions = {
            int(node): position for position, node in enumerate(observed_nodes)
        }
        for series in metadata.get("affected_series", []):
            node = int(series["node"])
            variable = int(series["variable"])
            position = observed_positions.get(node)
            if position is not None:
                restored[:, position, variable] = observed_clean[:, position, variable]
        return restored

    def _quality_metrics(
        self,
        observed: FloatArray,
        allow_constant: bool = False,
    ) -> dict[str, Any]:
        flattened = observed.reshape(observed.shape[0], -1)
        finite = bool(np.isfinite(flattened).all())
        variances = flattened.var(axis=0)
        non_constant = bool(np.all(variances > 1e-5))
        correlations = [
            abs(self._lag1_autocorrelation(column)) for column in flattened.T
        ]
        mean_autocorrelation = float(np.mean(correlations)) if correlations else 0.0

        num_variables = observed.shape[-1]
        variable_correlations: list[float] = []
        if num_variables > 1:
            variable_series = observed.mean(axis=1)
            non_constant_variables = variable_series.std(axis=0) > 1e-10
            if int(non_constant_variables.sum()) > 1:
                correlation_matrix = np.corrcoef(
                    variable_series[:, non_constant_variables],
                    rowvar=False,
                )
                upper_triangle = correlation_matrix[
                    np.triu_indices(correlation_matrix.shape[0], k=1)
                ]
                variable_correlations = np.abs(
                    upper_triangle[np.isfinite(upper_triangle)]
                ).tolist()

        return {
            "is_valid": bool(
                finite
                and (allow_constant or non_constant)
                and (
                    allow_constant
                    or mean_autocorrelation >= self.min_temporal_autocorrelation
                )
            ),
            "finite": finite,
            "min_variance": float(variances.min()),
            "max_variance": float(variances.max()),
            "mean_abs_lag1_autocorrelation": mean_autocorrelation,
            "mean_abs_variable_correlation": (
                float(np.mean(variable_correlations))
                if variable_correlations
                else 0.0
            ),
        }

    @staticmethod
    def _local_history_signal(
        values: FloatArray,
        time_index: int,
        history_length: int,
    ) -> float:
        if history_length == 0 or time_index == 0:
            return 0.0
        start = max(0, time_index - history_length)
        return float(values[start:time_index].sum() / history_length)

    @staticmethod
    def _lag1_autocorrelation(values: FloatArray) -> float:
        if len(values) < 2 or values[:-1].std() < 1e-10 or values[1:].std() < 1e-10:
            return 0.0
        correlation = np.corrcoef(values[:-1], values[1:])[0, 1]
        return float(correlation) if np.isfinite(correlation) else 0.0

    @staticmethod
    def _standardize_vector(values: FloatArray) -> FloatArray:
        std = values.std()
        return values - values.mean() if std < 1e-8 else (values - values.mean()) / std

    @staticmethod
    def _standardize_columns(values: FloatArray) -> FloatArray:
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True)
        return (values - mean) / np.where(std < 1e-6, 1.0, std)

    @staticmethod
    def _validate_ranges(
        num_nodes_range: tuple[int, int],
        sequence_length: int,
        min_variable_num: int,
        max_variable_num: int,
        max_node_variable_count: int | None,
        max_masked_ratio: float,
        spatial_source_ratio_range: tuple[float, float],
        root_variable_ratio_range: tuple[float, float],
        neighbor_coefficient: float,
        neighbor_exponent: float,
        min_neighbors: int,
        max_delay: int,
        max_history_length: int,
    ) -> None:
        if not 4 <= num_nodes_range[0] <= num_nodes_range[1]:
            raise ValueError("num_nodes_range must satisfy 4 <= min <= max.")
        if sequence_length < 8:
            raise ValueError("sequence_length must be at least 8.")
        if not 1 <= min_variable_num <= max_variable_num:
            raise ValueError(
                "variable range must satisfy 1 <= min_variable_num <= "
                "max_variable_num."
            )
        if max_node_variable_count is not None:
            if max_node_variable_count < 1:
                raise ValueError("max_node_variable_count must be positive.")
            if num_nodes_range[0] * min_variable_num > max_node_variable_count:
                raise ValueError(
                    "num_nodes_range[0] * min_variable_num must be <= "
                    "max_node_variable_count."
                )
        if not 0.0 < max_masked_ratio <= 0.5:
            raise ValueError("max_masked_ratio must lie in (0, 0.5].")
        if not 0.0 < spatial_source_ratio_range[0] <= spatial_source_ratio_range[1] < 1.0:
            raise ValueError(
                "spatial_source_ratio_range must satisfy 0 < min <= max < 1."
            )
        if not 0.0 < root_variable_ratio_range[0] <= root_variable_ratio_range[1] < 1.0:
            raise ValueError(
                "root_variable_ratio_range must satisfy 0 < min <= max < 1."
            )
        if neighbor_coefficient <= 0:
            raise ValueError("neighbor_coefficient must be positive.")
        if neighbor_exponent < 0:
            raise ValueError("neighbor_exponent must be non-negative.")
        if min_neighbors < 0:
            raise ValueError("min_neighbors must be at least 0.")
        if max_delay < 0 or max_history_length < 0:
            raise ValueError("max_delay and max_history_length must be non-negative.")

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class SpatialMotif:
    """A sampled spatial structural motif used by HiSTPrior."""

    motif: str
    coordinates: FloatArray
    adjacency: BoolArray
    delay_matrix: IntArray
    spatial_sources: IntArray
    communities: IntArray
    node_roles: list[str]
    metadata: dict[str, Any]

    @property
    def num_nodes(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.adjacency.sum())


class SpatialMotifBank:
    """Sample domain-shaped spatial structural motifs for HiSTPrior."""

    MOTIFS = (
        "road_corridor",
        "road_ring_hub",
        "river_basin",
        "air_advection_field",
        "city_grid_blocks",
        "sensor_clusters",
    )

    def __init__(
        self,
        max_delay: int = 24,
        spatial_source_ratio_range: tuple[float, float] = (0.05, 0.2),
        random_state: int | None = None,
    ) -> None:
        if max_delay < 0:
            raise ValueError("max_delay must be non-negative.")
        if not 0.0 < spatial_source_ratio_range[0] <= spatial_source_ratio_range[1] < 1.0:
            raise ValueError("spatial_source_ratio_range must satisfy 0 < min <= max < 1.")
        self.max_delay = int(max_delay)
        self.spatial_source_ratio_range = spatial_source_ratio_range
        self._rng = np.random.default_rng(random_state)

    def sample(
        self,
        motif: str,
        num_nodes: int,
        seed: int | None = None,
    ) -> SpatialMotif:
        if num_nodes < 4:
            raise ValueError("num_nodes must be at least 4.")
        if motif == "all":
            raise ValueError("Use sample_all() to sample every spatial motif.")
        if motif not in self.MOTIFS:
            raise ValueError(f"Unknown spatial SCM motif {motif!r}. Expected one of {self.MOTIFS}.")

        rng = np.random.default_rng(seed) if seed is not None else self._rng
        if motif == "road_corridor":
            motif_instance = self._sample_road_corridor(num_nodes, rng)
        elif motif == "road_ring_hub":
            motif_instance = self._sample_road_ring_hub(num_nodes, rng)
        elif motif == "river_basin":
            motif_instance = self._sample_river_basin(num_nodes, rng)
        elif motif == "air_advection_field":
            motif_instance = self._sample_air_advection_field(num_nodes, rng)
        elif motif == "city_grid_blocks":
            motif_instance = self._sample_city_grid_blocks(num_nodes, rng)
        else:
            motif_instance = self._sample_sensor_clusters(num_nodes, rng)
        return motif_instance

    def sample_all(self, num_nodes: int, seed: int | None = None) -> list[SpatialMotif]:
        rng = np.random.default_rng(seed)
        return [
            self.sample(motif, num_nodes, seed=int(rng.integers(0, np.iinfo(np.int32).max)))
            for motif in self.MOTIFS
        ]

    def _sample_road_corridor(self, num_nodes: int, rng: np.random.Generator) -> SpatialMotif:
        min_nodes_per_corridor = 3 if num_nodes >= 8 else 2
        num_corridors = _adaptive_corridor_count(num_nodes, rng, min_nodes_per_corridor)
        counts = _balanced_split_counts(num_nodes, num_corridors, rng, minimum=min_nodes_per_corridor)
        coords = np.zeros((num_nodes, 2), dtype=np.float64)
        communities = np.zeros(num_nodes, dtype=np.int64)
        station = np.zeros(num_nodes, dtype=np.float64)
        index = 0

        line_specs = _sample_corridor_lines(num_corridors, rng)
        for corridor in range(num_corridors):
            count = int(counts[corridor])
            direction, normal, center, length, bend = line_specs[corridor]
            values = _stratified_stations(count, rng)
            for value in values:
                point = center + (value - 0.5) * length * direction
                point += bend * np.sin(2.0 * np.pi * value) * normal
                point += rng.normal(0.0, 0.012) * direction
                point += rng.normal(0.0, 0.018) * normal
                coords[index] = point
                communities[index] = corridor
                station[index] = value
                index += 1

        coords = _normalize_coords(coords)
        adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
        for corridor in range(num_corridors):
            nodes = np.flatnonzero(communities == corridor)
            nodes = nodes[np.argsort(station[nodes])]
            _connect_path(adjacency, nodes)
            _connect_skip_edges(adjacency, nodes, rng, probability=0.22, max_skip=3)

        # Cross-corridor transfers near geometric intersections or shared hubs.
        bridge_pairs = _nearest_corridor_pairs(coords, communities, num_corridors)
        for left, right in bridge_pairs:
            left_nodes = np.flatnonzero(communities == left)
            right_nodes = np.flatnonzero(communities == right)
            _connect_nearest_bridge(adjacency, coords, left_nodes, right_nodes, bidirectional=True)

        spatial_sources = _sources_from_candidates(adjacency, np.argsort(station)[: max(2, num_corridors)])
        delays = self._delays_from_edges(adjacency, coords, rng, speed_scale=0.75)
        roles = ["corridor" for _ in range(num_nodes)]
        for node in spatial_sources:
            roles[int(node)] = "corridor_source"
        for node in _high_degree_nodes(adjacency, max(1, num_corridors)):
            roles[int(node)] = "transfer_hub"
        return self._motif(
            "road_corridor",
            coords,
            adjacency,
            delays,
            spatial_sources,
            communities,
            roles,
            {
                "num_corridors": num_corridors,
                "corridor_counts": counts.tolist(),
                "station_sampling": "stratified_jittered",
                "graph_semantics": "directed road corridors with sparse transfer bridges",
            },
        )

    def _sample_road_ring_hub(self, num_nodes: int, rng: np.random.Generator) -> SpatialMotif:
        min_ring_nodes = 3 if num_nodes < 12 else 6
        num_rings = _adaptive_ring_count(num_nodes, min_ring_nodes)
        num_hubs = _adaptive_hub_count(num_nodes, rng)
        num_hubs = min(num_hubs, max(0, num_nodes - num_rings * min_ring_nodes))
        while num_rings > 1 and num_nodes - num_hubs < num_rings * min_ring_nodes:
            num_rings -= 1
        connector_count = _adaptive_radial_connector_count(num_nodes, num_rings)
        connector_count = min(connector_count, max(0, num_nodes - num_hubs - num_rings * min_ring_nodes))
        ring_total = num_nodes - num_hubs - connector_count

        center = np.asarray([0.5, 0.5]) + rng.normal(0.0, 0.025, size=2)
        rotation = rng.uniform(0.0, np.pi)
        cos_r, sin_r = np.cos(rotation), np.sin(rotation)
        transform = np.asarray([[cos_r, -sin_r], [sin_r, cos_r]])
        base_radii = np.linspace(0.15, 0.44, num_rings)
        aspect = rng.uniform(0.72, 1.0)
        ring_specs = [
            _sample_irregular_ring_polygon(float(radius * rng.uniform(0.95, 1.06)), aspect, rng)
            for radius in base_radii
        ]
        perimeters = np.asarray([spec[1] for spec in ring_specs], dtype=np.float64)
        polygon_sides = [spec[2] for spec in ring_specs]
        ring_counts = _weighted_split_counts(ring_total, perimeters, rng, minimum=min_ring_nodes)

        coords = np.zeros((num_nodes, 2), dtype=np.float64)
        communities = np.zeros(num_nodes, dtype=np.int64)
        roles = ["ring" for _ in range(num_nodes)]
        ring_angles = np.full(num_nodes, np.nan, dtype=np.float64)
        radial_corridors = _stratified_angles(max(2, min(8, num_rings + int(np.sqrt(num_nodes) // 7))), rng)
        ring_nodes_by_level = []
        index = 0

        for ring in range(num_rings):
            count = int(ring_counts[ring])
            vertices = ring_specs[ring][0]
            local_points, angles = _sample_points_on_polygon(vertices, count, rng)
            nodes = np.arange(index, index + count)
            for local_point, angle in zip(local_points, angles):
                coords[index] = center + transform @ local_point + rng.normal(0.0, 0.008, size=2)
                communities[index] = ring
                ring_angles[index] = angle
                roles[index] = _ring_role(ring, num_rings)
                index += 1
            ring_nodes_by_level.append(nodes)

        hub_nodes = np.arange(index, index + num_hubs)
        for offset, node in enumerate(hub_nodes):
            coords[node] = center + rng.normal(0.0, 0.035, size=2)
            communities[node] = num_rings
            roles[node] = "hub"
            index += 1

        connector_nodes_by_corridor = {corridor: [] for corridor in range(len(radial_corridors))}
        for connector in range(connector_count):
            node = index
            corridor = connector % len(radial_corridors)
            angle = float(radial_corridors[corridor] + rng.normal(0.0, 0.06))
            level = rng.uniform(0.15, num_rings - 0.15)
            radius = np.interp(level, np.arange(num_rings), base_radii)
            local_point = np.asarray(
                [radius * np.cos(angle), radius * aspect * np.sin(angle)],
                dtype=np.float64,
            )
            coords[node] = center + transform @ local_point + rng.normal(0.0, 0.012, size=2)
            communities[node] = num_rings + 1 + corridor
            ring_angles[node] = angle % (2.0 * np.pi)
            roles[node] = "radial_connector"
            connector_nodes_by_corridor[corridor].append(node)
            index += 1

        coords = _normalize_coords(coords)
        graph_center = coords[hub_nodes].mean(axis=0) if len(hub_nodes) else coords.mean(axis=0)
        adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
        for nodes in ring_nodes_by_level:
            _connect_closed_loop(adjacency, nodes, rng, reverse_probability=0.5)
            _connect_skip_edges(adjacency, nodes, rng, probability=0.16, max_skip=3)

        inner_ring_nodes = ring_nodes_by_level[0]
        for hub in hub_nodes:
            nearest_inner = inner_ring_nodes[
                np.argsort(np.linalg.norm(coords[inner_ring_nodes] - coords[hub], axis=1))[: min(4, len(inner_ring_nodes))]
            ]
            for node in nearest_inner:
                adjacency[int(hub), int(node)] = True
                adjacency[int(node), int(hub)] = True

        for corridor, angle in enumerate(radial_corridors):
            radial_nodes = []
            for nodes in ring_nodes_by_level:
                radial_nodes.append(_nearest_angle_node(nodes, ring_angles, angle))
            radial_nodes.extend(connector_nodes_by_corridor[corridor])
            radial_nodes = np.asarray(radial_nodes, dtype=np.int64)
            distances = np.linalg.norm(coords[radial_nodes] - graph_center, axis=1)
            chain = radial_nodes[np.argsort(distances)]
            _connect_path(adjacency, chain)
            if len(chain) > 1 and rng.random() < 0.7:
                adjacency[chain[1:], chain[:-1]] = True
            if len(hub_nodes):
                hub = int(hub_nodes[np.argmin(np.linalg.norm(coords[hub_nodes] - coords[chain[0]], axis=1))])
                adjacency[hub, int(chain[0])] = True
                adjacency[int(chain[0]), hub] = True

        for inner, outer in zip(ring_nodes_by_level[:-1], ring_nodes_by_level[1:]):
            bridge_count = max(2, min(6, int(round((len(inner) + len(outer)) / 18))))
            bridge_angles = _stratified_angles(bridge_count, rng)
            for angle in bridge_angles:
                inner_node = _nearest_angle_node(inner, ring_angles, angle)
                outer_node = _nearest_angle_node(outer, ring_angles, angle + rng.normal(0.0, 0.08))
                adjacency[int(inner_node), int(outer_node)] = True
                if rng.random() < 0.45:
                    adjacency[int(outer_node), int(inner_node)] = True

        if len(hub_nodes):
            spatial_sources = hub_nodes.astype(np.int64)
        else:
            candidate_count = max(1, min(3, len(ring_nodes_by_level[0])))
            spatial_sources = _sources_from_candidates(adjacency, ring_nodes_by_level[0][:candidate_count])
        delays = self._delays_from_edges(adjacency, coords, rng, speed_scale=0.9)
        return self._motif(
            "road_ring_hub",
            coords,
            adjacency,
            delays,
            spatial_sources,
            communities,
            roles,
            {
                "num_rings": num_rings,
                "ring_counts": ring_counts.tolist(),
                "polygon_sides": polygon_sides,
                "num_hubs": num_hubs,
                "num_radial_connectors": connector_count,
                "graph_semantics": "nested irregular ring roads with radial transfer corridors and hubs",
            },
        )

    def _sample_river_basin(self, num_nodes: int, rng: np.random.Generator) -> SpatialMotif:
        min_nodes_per_segment = 1 if num_nodes < 12 else 2
        num_segments = _adaptive_river_segment_count(num_nodes, rng, min_nodes_per_segment)
        segments = _sample_river_tree_segments(num_segments, rng)
        segment_lengths = np.asarray([segment["length"] for segment in segments], dtype=np.float64)
        stream_order_weights = np.asarray(
            [1.35 / (1.0 + 0.22 * float(segment["stream_order"])) for segment in segments],
            dtype=np.float64,
        )
        counts = _weighted_split_counts(
            num_nodes,
            np.sqrt(segment_lengths) * stream_order_weights,
            rng,
            minimum=min_nodes_per_segment,
        )

        coords = np.zeros((num_nodes, 2), dtype=np.float64)
        communities = np.zeros(num_nodes, dtype=np.int64)
        downstream = np.zeros(num_nodes, dtype=np.float64)
        roles = ["tributary" for _ in range(num_nodes)]
        segment_station = np.zeros(num_nodes, dtype=np.float64)
        segment_nodes: list[IntArray] = []
        index = 0

        for segment_id, segment in enumerate(segments):
            count = int(counts[segment_id])
            values = _stratified_stations(count, rng)
            if segment_id == 0 and len(values):
                values[0] = 0.0
            nodes = np.arange(index, index + count)
            for value in values:
                point = _river_segment_point(segment, float(value))
                point += rng.normal(0.0, 0.007, size=2)
                coords[index] = point
                communities[index] = segment_id
                downstream[index] = float(segment["depth"]) + float(value)
                segment_station[index] = float(value)
                roles[index] = _river_role(int(segment["stream_order"]))
                index += 1
            segment_nodes.append(nodes)

        coords = _normalize_coords(coords)
        adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
        branch_points = []
        for segment_id, nodes in enumerate(segment_nodes):
            nodes = nodes[np.argsort(downstream[nodes])]
            _connect_path(adjacency, nodes)
            _connect_skip_edges(adjacency, nodes, rng, probability=0.16, max_skip=3)
            parent = segments[segment_id]["parent"]
            if parent is None:
                continue
            parent_nodes = segment_nodes[int(parent)]
            if len(parent_nodes) == 0 or len(nodes) == 0:
                continue
            parent_fraction = float(segments[segment_id]["parent_fraction"])
            branch_point = int(parent_nodes[np.argmin(np.abs(segment_station[parent_nodes] - parent_fraction))])
            child_head = int(nodes[0])
            child_mouth = int(nodes[-1])
            adjacency[child_mouth, branch_point] = True
            roles[branch_point] = "branch_confluence"
            roles[child_head] = "river_source"
            branch_points.append(branch_point)

        spatial_sources = np.flatnonzero(adjacency.sum(axis=0) == 0).astype(np.int64)
        for root in spatial_sources:
            roles[int(root)] = "river_source"
        out_degree = adjacency.sum(axis=1)
        for leaf in np.flatnonzero(out_degree == 0):
            if roles[int(leaf)] in {"tributary", "primary_tributary", "secondary_tributary", "main_stem"}:
                roles[int(leaf)] = "downstream_outlet"
        delays = self._delays_from_edges(adjacency, coords, rng, speed_scale=0.55)
        return self._motif(
            "river_basin",
            coords,
            adjacency,
            delays,
            spatial_sources,
            communities,
            roles,
            {
                "num_segments": num_segments,
                "segment_counts": counts.tolist(),
                "max_depth": int(max(segment["depth"] for segment in segments)),
                "max_stream_order": int(max(segment["stream_order"] for segment in segments)),
                "downhill_angle_rad": float(segments[0]["angle"]),
                "num_branch_points": int(len(np.unique(branch_points))),
                "node_allocation": "sqrt_length_weighted",
                "terrain_semantics": "global downhill gradient with side tributaries draining into a main stem",
                "graph_semantics": "directed upstream tributaries converging into a sinuous main stem",
            },
        )

    def _sample_air_advection_field(self, num_nodes: int, rng: np.random.Generator) -> SpatialMotif:
        num_sources = int(rng.integers(2, 5))
        centers = rng.uniform(0.15, 0.85, size=(num_sources, 2))
        labels = rng.integers(0, num_sources, size=num_nodes)
        coords = centers[labels] + rng.normal(0.0, rng.uniform(0.08, 0.16), size=(num_nodes, 2))
        coords = _normalize_coords(coords)
        wind_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        wind = np.asarray([np.cos(wind_angle), np.sin(wind_angle)])
        projection = coords @ wind
        adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
        for target in range(num_nodes):
            delta = coords[target] - coords
            downwind = delta @ wind
            crosswind = np.abs(delta @ np.asarray([-wind[1], wind[0]]))
            candidates = np.flatnonzero((downwind > 0.015) & (crosswind < 0.22))
            if len(candidates) == 0:
                continue
            score = downwind[candidates] + 1.5 * crosswind[candidates]
            parents = candidates[np.argsort(score)[: int(rng.integers(1, min(4, len(candidates)) + 1))]]
            adjacency[parents, target] = True
        spatial_sources = np.argsort(projection)[: max(2, int(round(num_nodes * 0.06)))].astype(np.int64)
        delays = self._delays_from_edges(adjacency, coords, rng, speed_scale=0.45)
        roles = ["air_sensor" for _ in range(num_nodes)]
        for node in spatial_sources:
            roles[int(node)] = "upwind_boundary"
        for node in _high_degree_nodes(adjacency, max(1, num_sources)):
            roles[int(node)] = "emission_source"
        return self._motif(
            "air_advection_field",
            coords,
            adjacency,
            delays,
            spatial_sources,
            labels.astype(np.int64),
            roles,
            {"num_plumes": num_sources, "wind_angle_rad": wind_angle, "graph_semantics": "upwind-to-downwind advection field"},
        )

    def _sample_city_grid_blocks(self, num_nodes: int, rng: np.random.Generator) -> SpatialMotif:
        num_districts = _adaptive_city_district_count(num_nodes)
        num_segments = _adaptive_city_segment_count(num_nodes)
        river = _sample_city_river(rng) if num_nodes >= 80 and rng.random() < 0.72 else None
        district_centers = _sample_city_district_centers(num_districts, rng, river)
        segments = _sample_city_street_segments(num_segments, district_centers, rng, river)
        segment_weights = np.asarray(
            [
                float(segment["length"]) * (1.45 if segment["kind"] == "arterial" else 1.15 if segment["kind"] == "collector" else 1.0)
                for segment in segments
            ],
            dtype=np.float64,
        )
        min_nodes_per_segment = 1
        counts = _weighted_split_counts(num_nodes, segment_weights, rng, minimum=min_nodes_per_segment)
        coords = np.zeros((num_nodes, 2), dtype=np.float64)
        communities = np.zeros(num_nodes, dtype=np.int64)
        street_station = np.zeros(num_nodes, dtype=np.float64)
        street_nodes: list[IntArray] = []
        roles = ["city_sensor" for _ in range(num_nodes)]
        index = 0

        for segment_id, segment in enumerate(segments):
            count = int(counts[segment_id])
            values = _stratified_stations(count, rng)
            nodes = np.arange(index, index + count)
            for value in values:
                point = _city_segment_point(segment, float(value))
                point += rng.normal(0.0, 0.0045, size=2)
                coords[index] = point
                communities[index] = int(segment["district"])
                street_station[index] = float(value)
                roles[index] = "arterial" if segment["kind"] == "arterial" else "collector" if segment["kind"] == "collector" else "city_sensor"
                index += 1
            street_nodes.append(nodes)

        coords = _normalize_coords(coords)
        adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
        for segment_id, nodes in enumerate(street_nodes):
            nodes = nodes[np.argsort(street_station[nodes])]
            _connect_path(adjacency, nodes)
            if rng.random() < 0.65:
                adjacency[nodes[1:], nodes[:-1]] = True
            if segments[segment_id]["kind"] in {"arterial", "collector"}:
                _connect_skip_edges(adjacency, nodes, rng, probability=0.45, max_skip=5)

        _connect_city_intersections(adjacency, coords, street_nodes, segments, rng, river)
        _connect_city_isolated_nodes(adjacency, coords, communities, river)
        arterial_nodes = np.concatenate(
            [nodes for nodes, segment in zip(street_nodes, segments) if segment["kind"] == "arterial"]
        )
        boundary_score = coords[:, 0] + coords[:, 1]
        root_candidates = arterial_nodes if len(arterial_nodes) else np.arange(num_nodes)
        spatial_sources = root_candidates[np.argsort(boundary_score[root_candidates])[: max(2, int(round(num_nodes * 0.04)))]].astype(np.int64)
        delays = self._delays_from_edges(adjacency, coords, rng, speed_scale=0.7)
        for node in spatial_sources:
            roles[int(node)] = "boundary_entry"
        return self._motif(
            "city_grid_blocks",
            coords,
            adjacency,
            delays,
            spatial_sources,
            communities,
            roles,
            {
                "num_districts": num_districts,
                "num_street_segments": num_segments,
                "street_counts": counts.tolist(),
                "num_arterials": int(sum(segment["kind"] == "arterial" for segment in segments)),
                "has_river_barrier": bool(river is not None),
                "num_bridges": int(sum(segment["kind"] == "bridge" for segment in segments)),
                "graph_semantics": "irregular city street network with curved roads, arterials, local grids, river barriers, and district blocks",
            },
        )

    def _sample_sensor_clusters(self, num_nodes: int, rng: np.random.Generator) -> SpatialMotif:
        max_clusters = min(7, num_nodes)
        min_clusters = min(3, max_clusters)
        num_clusters = int(rng.integers(min_clusters, max_clusters + 1))
        counts = _split_counts(num_nodes, num_clusters, rng, minimum=2)
        centers = rng.uniform(0.12, 0.88, size=(num_clusters, 2))
        coords = np.zeros((num_nodes, 2), dtype=np.float64)
        communities = np.zeros(num_nodes, dtype=np.int64)
        index = 0
        for cluster in range(num_clusters):
            count = int(counts[cluster])
            scale = rng.uniform(0.035, 0.11)
            coords[index : index + count] = centers[cluster] + rng.normal(0.0, scale, size=(count, 2))
            communities[index : index + count] = cluster
            index += count
        coords = _normalize_coords(coords)
        gradient = rng.normal(size=2)
        gradient /= np.linalg.norm(gradient) + 1e-12
        projection = coords @ gradient
        adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
        for cluster in range(num_clusters):
            nodes = np.flatnonzero(communities == cluster)
            _connect_knn_by_projection(adjacency, coords, nodes, projection, k=3)
        for left in range(num_clusters):
            for right in range(left + 1, num_clusters):
                if rng.random() < 0.45:
                    _connect_nearest_bridge(
                        adjacency,
                        coords,
                        np.flatnonzero(communities == left),
                        np.flatnonzero(communities == right),
                        bidirectional=rng.random() < 0.2,
                    )
        spatial_sources = np.argsort(projection)[: max(2, int(round(num_nodes * 0.06)))].astype(np.int64)
        delays = self._delays_from_edges(adjacency, coords, rng, speed_scale=0.65)
        roles = ["cluster_sensor" for _ in range(num_nodes)]
        for node in spatial_sources:
            roles[int(node)] = "cluster_source"
        return self._motif(
            "sensor_clusters",
            coords,
            adjacency,
            delays,
            spatial_sources,
            communities,
            roles,
            {"num_clusters": num_clusters, "graph_semantics": "clustered deployment with sparse inter-cluster bridges"},
        )


    def _delays_from_edges(
        self,
        adjacency: BoolArray,
        coordinates: FloatArray,
        rng: np.random.Generator,
        speed_scale: float,
    ) -> IntArray:
        delays = np.full(adjacency.shape, -1, dtype=np.int64)
        if self.max_delay == 0:
            delays[adjacency] = 0
            return delays
        edges = np.argwhere(adjacency)
        if len(edges) == 0:
            return delays
        distances = np.linalg.norm(coordinates[edges[:, 0]] - coordinates[edges[:, 1]], axis=1)
        base = 1.0 + distances / max(speed_scale, 1e-6) * max(self.max_delay / 2.0, 1.0)
        sampled = rng.poisson(np.clip(base, 0.2, None))
        sampled = np.clip(sampled, 1, self.max_delay)
        zero_mask = rng.random(len(edges)) < 0.08
        sampled[zero_mask] = 0
        delays[edges[:, 0], edges[:, 1]] = sampled.astype(np.int64)
        return delays

    def _motif(
        self,
        motif: str,
        coordinates: FloatArray,
        adjacency: BoolArray,
        delay_matrix: IntArray,
        spatial_sources: IntArray,
        communities: IntArray,
        node_roles: list[str],
        metadata: dict[str, Any],
    ) -> SpatialMotif:
        edge_count = int(adjacency.sum())
        degree = adjacency.sum(axis=0) + adjacency.sum(axis=1)
        metadata = {
            **metadata,
            "num_nodes": int(coordinates.shape[0]),
            "num_edges": edge_count,
            "num_spatial_sources": int(len(spatial_sources)),
            "mean_degree": float(degree.mean()) if len(degree) else 0.0,
            "max_degree": int(degree.max()) if len(degree) else 0,
            "mean_delay": float(delay_matrix[delay_matrix >= 0].mean()) if edge_count else 0.0,
        }
        return SpatialMotif(
            motif=motif,
            coordinates=coordinates.astype(np.float64),
            adjacency=adjacency.astype(bool),
            delay_matrix=delay_matrix.astype(np.int64),
            spatial_sources=np.sort(np.unique(spatial_sources).astype(np.int64)),
            communities=communities.astype(np.int64),
            node_roles=list(node_roles),
            metadata=metadata,
        )


def _normalize_coords(coords: FloatArray) -> FloatArray:
    coords = np.asarray(coords, dtype=np.float64)
    min_values = coords.min(axis=0, keepdims=True)
    max_values = coords.max(axis=0, keepdims=True)
    span = np.maximum(max_values - min_values, 1e-9)
    normalized = (coords - min_values) / span
    return np.clip(normalized, 0.0, 1.0)


def _split_counts(num_nodes: int, parts: int, rng: np.random.Generator, minimum: int = 1) -> IntArray:
    if parts < 1:
        raise ValueError("parts must be positive.")
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative.")
    if parts * minimum > num_nodes:
        if num_nodes == 0:
            return np.zeros(parts, dtype=np.int64)
        weights = np.full(parts, 1.0 / parts, dtype=np.float64)
        return rng.multinomial(num_nodes, weights).astype(np.int64)
    base = np.full(parts, minimum, dtype=np.int64)
    remaining = int(num_nodes - base.sum())
    if remaining <= 0:
        base[0] += num_nodes - int(base.sum())
        return base
    weights = rng.dirichlet(np.ones(parts))
    extra = rng.multinomial(remaining, weights)
    return base + extra.astype(np.int64)


def _adaptive_corridor_count(num_nodes: int, rng: np.random.Generator, minimum_count: int) -> int:
    max_corridors = max(2, min(18, num_nodes // minimum_count))
    base = int(round(np.sqrt(num_nodes) / 1.45))
    jitter = int(rng.integers(-1, 2))
    return int(np.clip(base + jitter, 2, max_corridors))


def _balanced_split_counts(num_nodes: int, parts: int, rng: np.random.Generator, minimum: int = 1) -> IntArray:
    if parts == 1:
        return np.asarray([num_nodes], dtype=np.int64)
    if parts * minimum > num_nodes:
        return _split_counts(num_nodes, parts, rng, minimum=minimum)
    counts = np.full(parts, num_nodes // parts, dtype=np.int64)
    counts[: num_nodes % parts] += 1
    rng.shuffle(counts)
    movable = int(np.maximum(counts - minimum, 0).sum())
    if movable <= 0:
        return counts

    jitter_budget = min(movable, max(1, int(round(0.08 * num_nodes))))
    for _ in range(jitter_budget):
        donors = np.flatnonzero(counts > minimum)
        if len(donors) == 0:
            break
        donor = int(rng.choice(donors))
        receiver = int(rng.integers(0, parts - 1))
        if receiver >= donor:
            receiver += 1
        counts[donor] -= 1
        counts[receiver] += 1
    return counts


def _weighted_split_counts(
    num_nodes: int,
    weights: FloatArray,
    rng: np.random.Generator,
    minimum: int = 1,
) -> IntArray:
    parts = int(len(weights))
    if parts == 1:
        return np.asarray([num_nodes], dtype=np.int64)
    if parts * minimum > num_nodes:
        return _balanced_split_counts(num_nodes, parts, rng, minimum=minimum)

    counts = np.full(parts, minimum, dtype=np.int64)
    remaining = int(num_nodes - counts.sum())
    if remaining <= 0:
        return counts

    weights = np.asarray(weights, dtype=np.float64)
    weights = np.maximum(weights, 1e-9)
    weights = weights / weights.sum()
    expected = remaining * weights
    extra = np.floor(expected).astype(np.int64)
    leftover = int(remaining - extra.sum())
    if leftover > 0:
        priorities = expected - extra + rng.uniform(0.0, 1e-6, size=parts)
        receivers = np.argsort(priorities)[-leftover:]
        extra[receivers] += 1
    counts += extra
    return counts


def _sample_corridor_lines(
    num_corridors: int,
    rng: np.random.Generator,
) -> list[tuple[FloatArray, FloatArray, FloatArray, float, float]]:
    if num_corridors <= 3:
        num_angle_groups = 1
    elif num_corridors <= 9:
        num_angle_groups = 2
    else:
        num_angle_groups = 3

    base_angle = rng.uniform(0.0, np.pi)
    angle_offsets = np.linspace(0.0, np.pi, num_angle_groups, endpoint=False)
    base_angles = base_angle + angle_offsets + rng.normal(0.0, 0.18, size=num_angle_groups)
    group_ids = np.arange(num_corridors) % num_angle_groups
    rng.shuffle(group_ids)
    specs = []
    for corridor, group_id in enumerate(group_ids):
        peers = np.flatnonzero(group_ids == group_id)
        rank = int(np.flatnonzero(peers == corridor)[0])
        peer_count = int(len(peers))
        lateral = 0.0 if peer_count == 1 else np.linspace(-0.42, 0.42, peer_count)[rank]

        angle = float(base_angles[int(group_id)] + rng.normal(0.0, 0.08))
        direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
        normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
        center = np.asarray([0.5, 0.5], dtype=np.float64)
        center += lateral * normal
        center += rng.normal(0.0, 0.08) * direction
        center += rng.normal(0.0, 0.035, size=2)
        length = float(rng.uniform(0.82, 1.28))
        bend = float(rng.normal(0.0, 0.055))
        specs.append((direction, normal, center, length, bend))
    return specs


def _stratified_stations(count: int, rng: np.random.Generator) -> FloatArray:
    if count <= 0:
        return np.asarray([], dtype=np.float64)
    values = (np.arange(count, dtype=np.float64) + rng.uniform(0.18, 0.82, size=count)) / count
    return np.sort(np.clip(values, 0.0, 1.0))


def _nearest_corridor_pairs(coords: FloatArray, communities: IntArray, num_corridors: int) -> list[tuple[int, int]]:
    if num_corridors < 2:
        return []

    pair_distances = []
    for left in range(num_corridors):
        left_nodes = np.flatnonzero(communities == left)
        if len(left_nodes) == 0:
            continue
        for right in range(left + 1, num_corridors):
            right_nodes = np.flatnonzero(communities == right)
            if len(right_nodes) == 0:
                continue
            distances = np.linalg.norm(coords[left_nodes, None, :] - coords[right_nodes][None, :, :], axis=-1)
            pair_distances.append((float(distances.min()), left, right))

    if num_corridors <= 4:
        return [(left, right) for _, left, right in pair_distances]

    max_pairs = max(num_corridors, int(round(1.35 * num_corridors)))
    neighbor_budget = 2 if num_corridors <= 10 else 1
    pair_distances.sort(key=lambda item: item[0])
    degrees = np.zeros(num_corridors, dtype=np.int64)
    selected: set[tuple[int, int]] = set()
    for _, left, right in pair_distances:
        if len(selected) >= max_pairs:
            break
        if degrees[left] >= neighbor_budget and degrees[right] >= neighbor_budget:
            continue
        selected.add((left, right))
        degrees[left] += 1
        degrees[right] += 1

    return sorted(selected)


def _adaptive_ring_count(num_nodes: int, minimum_count: int) -> int:
    max_rings = max(1, min(5, num_nodes // minimum_count))
    base = 1 + int(round(np.sqrt(num_nodes) / 5.0))
    return int(np.clip(base, 1, max_rings))


def _adaptive_hub_count(num_nodes: int, rng: np.random.Generator) -> int:
    no_hub_probability = 0.55 if num_nodes < 80 else 0.35
    if rng.random() < no_hub_probability:
        return 0
    upper = max(1, min(3, int(round(np.sqrt(num_nodes) / 8.0)) + 1))
    return int(rng.integers(1, upper + 1))


def _adaptive_radial_connector_count(num_nodes: int, num_rings: int) -> int:
    if num_rings <= 1 or num_nodes < 16:
        return 0
    fraction = 0.08 + 0.025 * min(num_rings - 1, 4)
    return int(round(num_nodes * fraction))


def _adaptive_river_segment_count(num_nodes: int, rng: np.random.Generator, minimum_count: int) -> int:
    max_segments = max(1, min(96, num_nodes // minimum_count))
    scale = 1.55 if num_nodes < 60 else 2.7
    base = int(round(np.sqrt(num_nodes) * scale))
    jitter = int(rng.integers(-3, 4))
    return int(np.clip(base + jitter, 1, max_segments))


def _blend_angles(first: float, second: float, first_weight: float) -> float:
    vector = first_weight * np.exp(1j * first) + (1.0 - first_weight) * np.exp(1j * second)
    return float(np.angle(vector))


def _unit(vector: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        return np.asarray([1.0, 0.0], dtype=np.float64)
    return np.asarray(vector, dtype=np.float64) / norm


def _river_segment_point(segment: dict[str, Any], station: float) -> FloatArray:
    start = np.asarray(segment["start"], dtype=np.float64)
    end = np.asarray(segment["end"], dtype=np.float64)
    direction = end - start
    normal = _unit(np.asarray([-direction[1], direction[0]], dtype=np.float64))
    station = float(np.clip(station, 0.0, 1.0))
    return start + station * direction + float(segment["bend"]) * np.sin(np.pi * station) * normal


def _river_role(stream_order: int) -> str:
    if stream_order == 0:
        return "main_stem"
    if stream_order == 1:
        return "primary_tributary"
    if stream_order == 2:
        return "secondary_tributary"
    return "tributary"


def _adaptive_city_district_count(num_nodes: int) -> int:
    return int(np.clip(round(np.sqrt(num_nodes) / 5.5), 2, 10))


def _adaptive_city_segment_count(num_nodes: int) -> int:
    if num_nodes < 30:
        return max(2, min(num_nodes, int(round(np.sqrt(num_nodes) * 1.35))))
    if num_nodes < 80:
        return int(np.clip(round(np.sqrt(num_nodes) * 2.6), 8, num_nodes // 2))
    return int(np.clip(round(np.sqrt(num_nodes) * 5.0), 22, min(180, int(round(num_nodes * 0.72)))))


def _sample_city_river(rng: np.random.Generator) -> dict[str, Any]:
    angle = float(rng.uniform(0.75, 1.25))
    direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    center = np.asarray([0.5, 0.5], dtype=np.float64) + rng.normal(0.0, 0.035, size=2)
    half_length = rng.uniform(0.62, 0.78)
    start = center - half_length * direction
    end = center + half_length * direction
    bend = rng.normal(0.0, 0.055)
    return {"start": start, "end": end, "direction": direction, "normal": normal, "bend": bend}


def _city_river_point(river: dict[str, Any], station: float) -> FloatArray:
    start = np.asarray(river["start"], dtype=np.float64)
    end = np.asarray(river["end"], dtype=np.float64)
    normal = np.asarray(river["normal"], dtype=np.float64)
    station = float(np.clip(station, 0.0, 1.0))
    return start + station * (end - start) + float(river["bend"]) * np.sin(np.pi * station) * normal


def _city_river_side(points: FloatArray, river: dict[str, Any]) -> FloatArray:
    start = np.asarray(river["start"], dtype=np.float64)
    normal = np.asarray(river["normal"], dtype=np.float64)
    return (np.asarray(points, dtype=np.float64) - start) @ normal


def _sample_city_district_centers(
    num_districts: int,
    rng: np.random.Generator,
    river: dict[str, Any] | None,
) -> FloatArray:
    centers = [np.asarray([0.5, 0.5], dtype=np.float64) + rng.normal(0.0, 0.035, size=2)]
    if river is not None:
        centers[0] = _city_river_point(river, rng.uniform(0.38, 0.62)) + rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.20) * river["normal"]
    if num_districts == 1:
        return np.asarray(centers, dtype=np.float64)
    angles = _stratified_angles(num_districts - 1, rng)
    for index, angle in enumerate(angles):
        if river is not None:
            side = -1.0 if index % 2 == 0 else 1.0
            station = rng.uniform(0.12, 0.88)
            along = rng.normal(0.0, 0.08) * river["direction"]
            lateral = side * rng.uniform(0.12, 0.34) * river["normal"]
            centers.append(_city_river_point(river, station) + along + lateral + rng.normal(0.0, 0.025, size=2))
        else:
            radius = rng.uniform(0.22, 0.46)
            centers.append(
                np.asarray([0.5, 0.5], dtype=np.float64)
                + radius * np.asarray([np.cos(angle), np.sin(angle)])
                + rng.normal(0.0, 0.035, size=2)
            )
    return np.clip(np.asarray(centers, dtype=np.float64), 0.06, 0.94)


def _sample_city_street_segments(
    num_segments: int,
    district_centers: FloatArray,
    rng: np.random.Generator,
    river: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    city_center = district_centers[0]
    num_arterials = max(2, min(7, int(round(np.sqrt(num_segments) * 0.62))))
    base_angle = rng.uniform(0.0, np.pi)
    arterial_axes = [
        base_angle + rng.normal(0.0, 0.06),
        base_angle + rng.uniform(1.30, 1.72) + rng.normal(0.0, 0.05),
    ]
    arterial_offsets = _stratified_stations(num_arterials, rng) * 2.0 - 1.0
    for index, offset in enumerate(arterial_offsets):
        angle = arterial_axes[index % 2]
        direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
        normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
        center = city_center + offset * rng.uniform(0.10, 0.26) * normal + rng.normal(0.0, 0.035) * direction
        half_length = rng.uniform(0.46, 0.66)
        start = center - half_length * direction
        end = center + half_length * direction
        segments.append(_city_segment(start, end, 0, "arterial", rng, bend_scale=0.035))

    if river is not None:
        for side in (-1.0, 1.0):
            offset = side * rng.uniform(0.045, 0.075) * river["normal"]
            start = _city_river_point(river, 0.04) + offset
            end = _city_river_point(river, 0.96) + offset
            segments.append(_city_segment(start, end, 0, "riverfront", rng, bend_scale=0.018, control_hint=river))
        bridge_count = max(1, min(4, int(round(np.sqrt(num_segments) / 2.6))))
        for station in _stratified_stations(bridge_count, rng) * 0.72 + 0.14:
            center = _city_river_point(river, float(station))
            half_width = rng.uniform(0.055, 0.095)
            start = center - half_width * river["normal"]
            end = center + half_width * river["normal"]
            segments.append(_city_segment(start, end, 0, "bridge", rng, bend_scale=0.004))

    remaining = max(0, num_segments - len(segments))
    district_weights = np.exp(-3.0 * np.linalg.norm(district_centers - city_center, axis=1))
    district_weights = 0.45 + district_weights
    district_counts = _weighted_split_counts(remaining, district_weights, rng, minimum=0) if remaining else np.zeros(len(district_centers), dtype=np.int64)
    for district, count in enumerate(district_counts):
        if count <= 0:
            continue
        center = district_centers[district]
        rotation = rng.uniform(0.0, np.pi)
        cross_angle = rotation + rng.uniform(1.28, 1.72)
        directions = [
            np.asarray([np.cos(rotation), np.sin(rotation)], dtype=np.float64),
            np.asarray([np.cos(cross_angle), np.sin(cross_angle)], dtype=np.float64),
        ]
        extent = rng.uniform(0.14, 0.28) * (1.15 if district == 0 else 1.0)
        family_counts = np.asarray([count // 2, count - count // 2], dtype=np.int64)
        for motif, family_count in enumerate(family_counts):
            if family_count <= 0:
                continue
            direction = directions[motif]
            normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
            offsets = _stratified_stations(int(family_count), rng) * 2.0 - 1.0
            for local, offset in enumerate(offsets):
                length = extent * rng.uniform(0.92, 1.34)
                lateral = offset * extent * rng.uniform(0.82, 1.04)
                along_shift = rng.normal(0.0, 0.035) * direction
                mid = center + lateral * normal + along_shift + rng.normal(0.0, 0.008, size=2)
                start = mid - length * direction
                end = mid + length * direction
                if river is not None:
                    center_side = float(_city_river_side(center[None, :], river)[0])
                    start_side = float(_city_river_side(start[None, :], river)[0])
                    end_side = float(_city_river_side(end[None, :], river)[0])
                    if np.sign(start_side) != np.sign(center_side):
                        start = mid - rng.uniform(0.32, 0.55) * length * direction
                    if np.sign(end_side) != np.sign(center_side):
                        end = mid + rng.uniform(0.32, 0.55) * length * direction
                kind = "collector" if local == 0 or (motif == 1 and local % 6 == 0) else "local"
                segments.append(_city_segment(start, end, district, kind, rng, bend_scale=0.016))

    return segments[:num_segments]


def _city_segment(
    start: FloatArray,
    end: FloatArray,
    district: int,
    kind: str,
    rng: np.random.Generator,
    bend_scale: float,
    control_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    control_points = _city_segment_control_points(start, end, rng, bend_scale, control_hint)
    length = float(np.linalg.norm(np.diff(control_points, axis=0), axis=1).sum())
    return {
        "start": start,
        "end": end,
        "control_points": control_points,
        "district": district,
        "kind": kind,
        "length": max(length, 1e-4),
        "bend": rng.normal(0.0, bend_scale),
    }


def _city_segment_control_points(
    start: FloatArray,
    end: FloatArray,
    rng: np.random.Generator,
    bend_scale: float,
    control_hint: dict[str, Any] | None,
) -> FloatArray:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    if control_hint is not None:
        return np.asarray([start, (start + end) / 2.0 + float(control_hint["bend"]) * control_hint["normal"], end], dtype=np.float64)
    direction = end - start
    normal = _unit(np.asarray([-direction[1], direction[0]], dtype=np.float64))
    if np.linalg.norm(direction) < 1e-9:
        return np.asarray([start, end], dtype=np.float64)
    if rng.random() < 0.55:
        mid = (start + end) / 2.0 + rng.normal(0.0, bend_scale * 1.4) * normal
        return np.asarray([start, mid, end], dtype=np.float64)
    first = start + 0.35 * direction + rng.normal(0.0, bend_scale) * normal
    second = start + 0.70 * direction + rng.normal(0.0, bend_scale) * normal
    return np.asarray([start, first, second, end], dtype=np.float64)


def _city_segment_point(segment: dict[str, Any], station: float) -> FloatArray:
    control_points = np.asarray(segment["control_points"], dtype=np.float64)
    station = float(np.clip(station, 0.0, 1.0))
    edges = np.diff(control_points, axis=0)
    lengths = np.maximum(np.linalg.norm(edges, axis=1), 1e-9)
    cumulative = np.cumsum(lengths)
    distance = station * float(cumulative[-1])
    segment_index = int(np.searchsorted(cumulative, distance, side="right"))
    segment_index = min(segment_index, len(edges) - 1)
    previous = 0.0 if segment_index == 0 else float(cumulative[segment_index - 1])
    fraction = (distance - previous) / float(lengths[segment_index])
    return control_points[segment_index] + fraction * edges[segment_index]


def _connect_city_intersections(
    adjacency: BoolArray,
    coords: FloatArray,
    street_nodes: list[IntArray],
    segments: list[dict[str, Any]],
    rng: np.random.Generator,
    river: dict[str, Any] | None,
) -> None:
    max_pairs = min(3 * len(street_nodes), 300)
    candidates = []
    for left in range(len(street_nodes)):
        left_nodes = street_nodes[left]
        if len(left_nodes) == 0:
            continue
        for right in range(left + 1, len(street_nodes)):
            right_nodes = street_nodes[right]
            if len(right_nodes) == 0:
                continue
            same_district = segments[left]["district"] == segments[right]["district"]
            arterial_pair = "arterial" in {segments[left]["kind"], segments[right]["kind"]}
            bridge_pair = "bridge" in {segments[left]["kind"], segments[right]["kind"]}
            riverfront_pair = "riverfront" in {segments[left]["kind"], segments[right]["kind"]}
            if not (same_district or arterial_pair or bridge_pair or riverfront_pair or rng.random() < 0.035):
                continue
            distances = np.linalg.norm(coords[left_nodes, None, :] - coords[right_nodes][None, :, :], axis=-1)
            left_index, right_index = np.unravel_index(int(np.argmin(distances)), distances.shape)
            distance = float(distances[left_index, right_index])
            if river is not None and not (bridge_pair or riverfront_pair):
                left_side = float(_city_river_side(coords[[int(left_nodes[left_index])]], river)[0])
                right_side = float(_city_river_side(coords[[int(right_nodes[right_index])]], river)[0])
                if np.sign(left_side) != np.sign(right_side):
                    continue
            threshold = 0.032 if same_district else 0.05 if arterial_pair else 0.042 if bridge_pair else 0.026
            if distance <= threshold:
                candidates.append((distance, int(left_nodes[left_index]), int(right_nodes[right_index]), arterial_pair or bridge_pair))
    candidates.sort(key=lambda item: item[0])
    for _, left_node, right_node, arterial_pair in candidates[:max_pairs]:
        adjacency[left_node, right_node] = True
        if arterial_pair or rng.random() < 0.72:
            adjacency[right_node, left_node] = True


def _connect_city_isolated_nodes(
    adjacency: BoolArray,
    coords: FloatArray,
    communities: IntArray,
    river: dict[str, Any] | None,
) -> None:
    degree = adjacency.sum(axis=0) + adjacency.sum(axis=1)
    isolated = np.flatnonzero(degree == 0)
    if len(isolated) == 0:
        return
    river_side = _city_river_side(coords, river) if river is not None else None
    for node in isolated:
        candidates = np.flatnonzero(np.arange(len(coords)) != node)
        same_community = candidates[communities[candidates] == communities[node]]
        if len(same_community):
            candidates = same_community
        if river_side is not None:
            same_side = candidates[np.sign(river_side[candidates]) == np.sign(river_side[node])]
            if len(same_side):
                candidates = same_side
        distances = np.linalg.norm(coords[candidates] - coords[node], axis=1)
        target = int(candidates[int(np.argmin(distances))])
        adjacency[int(node), target] = True
        adjacency[target, int(node)] = True


def _sample_river_tree_segments(num_segments: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    downhill_angle = float(rng.uniform(-0.58, 0.58))
    downhill = np.asarray([np.cos(downhill_angle), np.sin(downhill_angle)], dtype=np.float64)
    cross_slope = np.asarray([-downhill[1], downhill[0]], dtype=np.float64)
    basin_center = np.asarray([0.5, 0.5], dtype=np.float64) + rng.normal(0.0, 0.035, size=2)
    upstream_head = basin_center - rng.uniform(0.42, 0.50) * downhill + rng.normal(0.0, 0.10) * cross_slope
    downstream_mouth = basin_center + rng.uniform(0.42, 0.52) * downhill + rng.normal(0.0, 0.07) * cross_slope
    angle = downhill_angle
    length = float(np.linalg.norm(downstream_mouth - upstream_head))
    segments: list[dict[str, Any]] = [
        {
            "start": upstream_head,
            "end": downstream_mouth,
            "angle": angle,
            "length": length,
            "depth": 0,
            "parent": None,
            "parent_fraction": 0.0,
            "stream_order": 0,
            "side": 0.0,
            "downhill": downhill,
            "bend": rng.normal(0.0, 0.055),
        }
    ]

    while len(segments) < num_segments:
        parent_ids = np.asarray(
            [index for index, segment in enumerate(segments) if int(segment["stream_order"]) < 4],
            dtype=np.int64,
        )
        parent_weights = np.asarray(
            [
                float(segments[index]["length"]) * (1.65 if int(segments[index]["stream_order"]) == 0 else 1.0)
                / (1.0 + 0.55 * float(segments[index]["stream_order"]))
                for index in parent_ids
            ],
            dtype=np.float64,
        )
        parent_weights = parent_weights / parent_weights.sum()
        parent_id = int(rng.choice(parent_ids, p=parent_weights))
        parent = segments[parent_id]
        remaining = num_segments - len(segments)
        if remaining >= 3 and int(parent["stream_order"]) <= 1 and rng.random() < 0.20:
            child_count = 3
        elif remaining >= 2:
            child_count = 2 if rng.random() < 0.62 else 1
        else:
            child_count = 1

        branch_fractions = _stratified_stations(child_count, rng) * 0.78 + 0.10
        for branch_fraction in branch_fractions[:remaining]:
            mouth = _river_segment_point(parent, float(branch_fraction))
            parent_direction = _unit(np.asarray(parent["end"]) - np.asarray(parent["start"]))
            parent_normal = np.asarray([-parent_direction[1], parent_direction[0]], dtype=np.float64)
            downhill = np.asarray(parent["downhill"], dtype=np.float64)
            side = -1.0 if rng.random() < 0.5 else 1.0
            if parent["side"] != 0.0 and rng.random() < 0.62:
                side = float(parent["side"])
            lateral = rng.uniform(0.35, 0.90)
            parent_bias = rng.uniform(0.10, 0.38)
            downhill_bias = rng.uniform(0.55, 0.88)
            if rng.random() < 0.35:
                lateral *= rng.uniform(0.35, 0.65)
                parent_bias += rng.uniform(0.18, 0.35)
            child_flow = _unit(downhill_bias * downhill + parent_bias * parent_direction - side * lateral * parent_normal)
            if float(np.dot(child_flow, downhill)) < 0.25:
                child_flow = _unit(child_flow + 0.55 * downhill)
            child_length = float(max(0.035, parent["length"] * rng.uniform(0.24, 0.52)))
            head = mouth - child_length * child_flow
            child_angle = float(np.arctan2(mouth[1] - head[1], mouth[0] - head[0]))
            segments.append(
                {
                    "start": head,
                    "end": mouth,
                    "angle": child_angle,
                    "length": child_length,
                    "depth": int(parent["depth"]) + 1,
                    "parent": parent_id,
                    "parent_fraction": float(branch_fraction),
                    "stream_order": int(parent["stream_order"]) + 1,
                    "side": side,
                    "downhill": downhill,
                    "bend": rng.normal(0.0, 0.025),
                }
            )
            if len(segments) >= num_segments:
                break

    return segments


def _stratified_angles(count: int, rng: np.random.Generator) -> FloatArray:
    if count <= 0:
        return np.asarray([], dtype=np.float64)
    values = (np.arange(count, dtype=np.float64) + rng.uniform(0.12, 0.88, size=count)) / count
    angles = np.sort(values * 2.0 * np.pi)
    return angles.astype(np.float64)


def _sample_irregular_ring_polygon(
    radius: float,
    aspect: float,
    rng: np.random.Generator,
) -> tuple[FloatArray, float, int]:
    sides = int(rng.integers(4, 11))
    angles = _stratified_angles(sides, rng)
    corner_radii = radius * rng.uniform(0.86, 1.16, size=sides)
    vertices = np.column_stack(
        (
            corner_radii * np.cos(angles),
            aspect * corner_radii * np.sin(angles),
        )
    ).astype(np.float64)
    edges = np.roll(vertices, -1, axis=0) - vertices
    perimeter = float(np.linalg.norm(edges, axis=1).sum())
    return vertices, perimeter, sides


def _sample_points_on_polygon(
    vertices: FloatArray,
    count: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    if count <= 0:
        return np.zeros((0, 2), dtype=np.float64), np.asarray([], dtype=np.float64)

    next_vertices = np.roll(vertices, -1, axis=0)
    edges = next_vertices - vertices
    lengths = np.maximum(np.linalg.norm(edges, axis=1), 1e-9)
    cumulative = np.cumsum(lengths)
    perimeter = float(cumulative[-1])
    distances = (np.arange(count, dtype=np.float64) + rng.uniform(0.14, 0.86, size=count)) / count
    distances = np.sort(distances * perimeter)
    segment_indices = np.searchsorted(cumulative, distances, side="right")
    previous = np.concatenate(([0.0], cumulative[:-1]))
    offsets = distances - previous[segment_indices]
    fractions = offsets / lengths[segment_indices]
    points = vertices[segment_indices] + fractions[:, None] * edges[segment_indices]

    tangent = edges[segment_indices] / lengths[segment_indices, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    points += rng.normal(0.0, 0.004, size=(count, 1)) * tangent
    points += rng.normal(0.0, 0.006, size=(count, 1)) * normal
    angles = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2.0 * np.pi)
    return points.astype(np.float64), angles.astype(np.float64)


def _ring_role(ring: int, num_rings: int) -> str:
    if num_rings == 1:
        return "ring"
    if ring == 0:
        return "inner_ring"
    if ring == num_rings - 1:
        return "outer_ring"
    return "middle_ring"


def _connect_closed_loop(
    adjacency: BoolArray,
    nodes: IntArray,
    rng: np.random.Generator,
    reverse_probability: float,
) -> None:
    if len(nodes) < 2:
        return
    for index, source in enumerate(nodes):
        target = int(nodes[(index + 1) % len(nodes)])
        adjacency[int(source), target] = True
        if rng.random() < reverse_probability:
            adjacency[target, int(source)] = True


def _nearest_angle_node(nodes: IntArray, node_angles: FloatArray, angle: float) -> int:
    if len(nodes) == 0:
        raise ValueError("nodes must be non-empty.")
    differences = np.abs(np.angle(np.exp(1j * (node_angles[nodes] - angle))))
    return int(nodes[int(np.argmin(differences))])


def _connect_path(adjacency: BoolArray, nodes: IntArray) -> None:
    if len(nodes) < 2:
        return
    adjacency[nodes[:-1], nodes[1:]] = True


def _connect_skip_edges(
    adjacency: BoolArray,
    nodes: IntArray,
    rng: np.random.Generator,
    probability: float,
    max_skip: int,
) -> None:
    if len(nodes) < 3:
        return
    for start in range(len(nodes) - 2):
        if rng.random() < probability:
            skip = int(rng.integers(2, min(max_skip, len(nodes) - start - 1) + 1))
            adjacency[int(nodes[start]), int(nodes[start + skip])] = True


def _connect_nearest_bridge(
    adjacency: BoolArray,
    coords: FloatArray,
    left_nodes: IntArray,
    right_nodes: IntArray,
    bidirectional: bool = False,
) -> None:
    if len(left_nodes) == 0 or len(right_nodes) == 0:
        return
    distances = np.linalg.norm(coords[left_nodes, None, :] - coords[right_nodes][None, :, :], axis=-1)
    left_index, right_index = np.unravel_index(int(np.argmin(distances)), distances.shape)
    source = int(left_nodes[left_index])
    target = int(right_nodes[right_index])
    adjacency[source, target] = True
    if bidirectional:
        adjacency[target, source] = True


def _connect_knn_by_projection(
    adjacency: BoolArray,
    coords: FloatArray,
    nodes: IntArray,
    projection: FloatArray,
    k: int,
) -> None:
    if len(nodes) < 2:
        return
    for target in nodes:
        candidates = nodes[projection[nodes] < projection[target]]
        if len(candidates) == 0:
            continue
        distances = np.linalg.norm(coords[candidates] - coords[target], axis=1)
        parents = candidates[np.argsort(distances)[: min(k, len(candidates))]]
        adjacency[parents, int(target)] = True


def _sources_from_candidates(adjacency: BoolArray, candidates: IntArray) -> IntArray:
    candidates = np.asarray(candidates, dtype=np.int64)
    no_parent = np.flatnonzero(adjacency.sum(axis=0) == 0).astype(np.int64)
    roots = np.unique(np.concatenate([candidates, no_parent[: max(1, len(candidates))]])).astype(np.int64)
    return roots


def _high_degree_nodes(adjacency: BoolArray, count: int) -> IntArray:
    degree = adjacency.sum(axis=0) + adjacency.sum(axis=1)
    if len(degree) == 0:
        return np.asarray([], dtype=np.int64)
    return np.argsort(degree)[-count:].astype(np.int64)

"""Frozen local paired/unpaired retrieval and signature distances."""

from dataclasses import dataclass

import numpy as np

from backend.src.trajectory_flow.geometric_support import geometry_features


@dataclass(frozen=True)
class GeometricBank:
    rows: tuple[dict, ...]
    groups: dict
    k: int
    scales: dict

    @classmethod
    def load(cls, path, config, model, k, signature_count, scales):
        from backend.experiments.trajectory_flow.anchor_data import iter_records, physical_fingerprint
        from backend.experiments.trajectory_flow.geometric_scenes import scene_support
        from backend.src.expert.scenes import Scene

        if not 1 <= k <= 1000:
            raise ValueError("Invalid K")
        rows, buckets, seen = [], {}, set()
        for row in iter_records(path):
            scene = Scene.from_record(row["observation"])
            support = scene_support(scene, config, model)
            members = row["members"]
            expected = {"safe", "unsafe"} if support.kind == "blocking" else {"safe"}
            if (row["fingerprint"] in seen or row["fingerprint"] != physical_fingerprint(row["observation"])
                    or row["kind"] != support.kind
                    or np.asarray(row["support"]).shape != (13, 2)
                    or not np.allclose(row["support"], support.vectors, rtol=0, atol=1e-9)
                    or set(members) != expected or row["guidance"] not in model.guidance
                    or row["guidance"] not in ({"left", "right"} if support.kind == "blocking" else {"nominal"})
                    or (support.kind == "blocking" and members["safe"]["seed"] == members["unsafe"]["seed"])):
                raise ValueError("Invalid geometric bank row")
            for name, member in members.items():
                signature = np.asarray(member["signature"], float)
                if (member["label"] != name or member["validation"]["valid"] != (name == "safe")
                        or signature.shape != (signature_count, model.codec.dimension - 4)
                        or not np.isfinite(signature).all()):
                    raise ValueError("Invalid bank member")
            seen.add(row["fingerprint"])
            buckets.setdefault((support.kind, row["guidance"]), []).append(len(rows))
            rows.append(row)
        groups = {}
        for key, indices in buckets.items():
            group = [rows[i] for i in indices]
            groups[key] = (np.asarray(indices), geometry_features(
                np.asarray([r["support"] for r in group]), key[0], scales[":".join(key)]),
                np.asarray([r["members"]["safe"]["signature"] for r in group]),
                np.asarray([r["members"]["unsafe"]["signature"] for r in group])
                if key[0] == "blocking" else None)
        return cls(tuple(rows), groups, k, scales)

    def retrieve(self, support, guidance):
        group = self.groups.get((support.kind, guidance))
        if group is None:
            raise ValueError(f"No compatible bank for {support.kind}/{guidance}")
        indices, geometry, safe, unsafe = group
        feature = geometry_features(support.vectors, support.kind, self.scales[f"{support.kind}:{guidance}"])
        distance = np.linalg.norm(geometry - feature, axis=1)
        local = np.argsort(distance, kind="stable")[:self.k]
        return indices[local], safe[local], None if unsafe is None else unsafe[local]

    def distance_to(self, support, guidance, index: int) -> float:
        row = self.rows[index]
        if row["kind"] != support.kind or row["guidance"] != guidance:
            raise ValueError("Incompatible geometry reference")
        scales = self.scales[f"{support.kind}:{guidance}"]
        features = geometry_features(np.stack((support.vectors, row["support"])), support.kind, scales)
        return float(np.linalg.norm(features[0] - features[1]))

    def score(self, support, guidance, signature):
        indices, safe, unsafe = self.retrieve(support, guidance)
        values = np.asarray(signature, float)
        if values.shape != safe.shape[1:] or not np.isfinite(values).all():
            raise ValueError("Invalid query signature")
        def distance(refs):
            return float(np.linalg.norm(refs - values, axis=(1, 2)).min() / np.sqrt(len(values)))
        return distance(safe), None if unsafe is None else distance(unsafe), indices


def accepted(ds, du, cutoff):
    return ds <= cutoff["r_safe"] and (du is None or du > cutoff["r_unsafe"])

"""Small composition-screening interface using the deployed scientific resources."""
import pandas as pd
import re
from .composition import generate_candidates, canonical_composition
from .resources import data_root, supplementary, verify_model_resources
from .descriptors import reference_descriptors, reconstruct_descriptors
from .joint_selection import calculate_joint_selection, rank_candidates

class HESSDiscovery:
    def __init__(self, root):
        self.data_root = data_root(root)
        self._basin = None
        self._efa = None
        self._reference_predictions = None

    @classmethod
    def from_pretrained(cls, data_root=None):
        """Use installed pretrained resources; never fit a replacement model."""
        supplementary(1, data_root)
        verify_model_resources(data_root)
        return cls(data_root)

    generate_candidates = staticmethod(generate_candidates)
    calculate_joint_selection = staticmethod(calculate_joint_selection)
    rank_candidates = staticmethod(rank_candidates)

    def calculate_descriptors(self, candidates, source="deposited"):
        """Return deposited descriptor inputs, or explicitly reconstruct raw sources."""
        names = self._names(candidates)
        if source == "deposited":
            return reference_descriptors(names, self.data_root)
        if source == "source_lookup":
            return reconstruct_descriptors(names, self.data_root)
        raise ValueError("Descriptor source must be deposited or source_lookup.")

    @staticmethod
    def _names(candidates):
        values = candidates.Composition if isinstance(candidates, pd.DataFrame) else candidates
        if isinstance(values, str):
            values = [values]
        names = [canonical_composition(c) for c in values]
        if not names or len(set(names)) != len(names):
            raise ValueError("Provide a nonempty pool without repeated compositions.")
        return names

    def predict_efa(self, candidates):
        """Perform genuine inference with the selected checkpoint."""
        if self._efa is None:
            from .inference import EFAPredictor
            self._efa = EFAPredictor(self.data_root)
        return self._efa.predict(self._names(candidates))

    def calculate_basin_support(self, candidates):
        """Recompute support from the fitted geometry and original calibration."""
        if self._basin is None:
            from .basin import BasinSupport
            self._basin = BasinSupport(self.data_root)
        return self._basin.predict(self._names(candidates))

    def screen(self, candidates=None, pool="reference", predictions="inference"):
        """Screen against the original full universe or an explicitly custom pool.

        predictions='frozen' is a declared reference reproduction mode, not new
        inference. The default performs the deployed individual-graph inference.
        """
        if pool not in ["reference", "custom"] or predictions not in ["inference", "frozen"]:
            raise ValueError("Use pool=reference/custom and predictions=inference/frozen.")
        names = self._names(generate_candidates() if candidates is None else candidates)
        frame = generate_candidates() if pool == "reference" else pd.DataFrame({"Composition": names, "n_metals": [len(re.findall(r'[A-Z][a-z]?', c.split(')')[0])) for c in names]})
        frame["Basin_score"] = self.calculate_basin_support(frame)
        if predictions == "inference":
            if pool == "reference" and self._reference_predictions is not None:
                values = self._reference_predictions
            else:
                values = self.predict_efa(frame)
                if pool == "reference":
                    self._reference_predictions = values
            frame["Predicted_EFA"] = values
        else:
            stored = pd.read_csv(supplementary(1, self.data_root) / "screening/candidate_pool_scores.csv", float_precision="round_trip").set_index("Composition")
            frame["Predicted_EFA"] = stored.loc[frame.Composition, "Predicted_EFA"].to_numpy()
        result = rank_candidates(calculate_joint_selection(frame)).set_index("Composition").loc[names].reset_index()
        result["ranking_pool"] = pool
        result["efa_source"] = predictions
        result.attrs.update(reference_pool=pool, predictions=predictions, descriptor_source="deposited frozen inputs; see MSI provenance")
        return result

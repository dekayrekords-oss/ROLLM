"""NVIDIA GR00T-Mimic & GR00T-Dreams inspired synthetic trajectory augmentation."""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List


_INSTRUCTION_PARAPHRASES = [
    "{base}",
    "execute trajectory: {base}",
    "robot action command: {base}",
    "smoothly {base} with obstacle avoidance",
]


class MimicDreamsAugmentor:
    """Multiplies successful robot trajectories into diverse synthetic training data.

    Mirrors NVIDIA's GR00T-Mimic (geometric trajectory transformation) and
    GR00T-Dreams (world-model consistency perturbations):
      1. Spatial translation jitter preserving relative `(target - robot)` geometry
      2. Action-chunk micro-noise regularization for smooth flow-matching policies
      3. Natural-language instruction paraphrasing to improve language grounding
    """

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def augment(
        self, trajectories: List[Dict[str, Any]], factor: int = 3
    ) -> List[Dict[str, Any]]:
        """Expand high-reward trajectories into `factor` synthetic variations each."""
        synthetic: List[Dict[str, Any]] = []
        for traj in trajectories:
            if traj.get("collided", False):
                continue
            for _ in range(factor):
                shift_x = self.rng.uniform(-0.08, 0.08)
                shift_y = self.rng.uniform(-0.08, 0.08)

                state = list(traj["state"])
                next_state = list(traj["next_state"])
                # Shift robot (0,1) and target (6,7) coherently so relative vector is preserved
                state[0] = max(0.05, min(0.95, state[0] + shift_x))
                state[1] = max(0.05, min(0.95, state[1] + shift_y))
                state[6] = max(0.05, min(0.95, state[6] + shift_x))
                state[7] = max(0.05, min(0.95, state[7] + shift_y))

                next_state[0] = max(0.05, min(0.95, next_state[0] + shift_x))
                next_state[1] = max(0.05, min(0.95, next_state[1] + shift_y))
                next_state[6] = max(0.05, min(0.95, next_state[6] + shift_x))
                next_state[7] = max(0.05, min(0.95, next_state[7] + shift_y))

                chunk = []
                for step_act in traj["action_chunk"]:
                    noisy = [
                        max(-1.0, min(1.0, a + self.rng.gauss(0.0, 0.025)))
                        for a in step_act
                    ]
                    chunk.append(noisy)

                template = self.rng.choice(_INSTRUCTION_PARAPHRASES)
                item = copy.deepcopy(traj)
                item["instruction"] = template.format(base=traj["instruction"])
                item["state"] = state
                item["next_state"] = next_state
                item["action_chunk"] = chunk
                item["source"] = "groot_mimic_synthetic"
                synthetic.append(item)
        return synthetic

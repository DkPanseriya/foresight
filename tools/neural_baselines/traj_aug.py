"""Rotation augmentation hook for Trajectron++ training scenes (same as experiments/pedestrians/process_data.augment).

Kept in its own module with no project imports: dill pickles it by reference, and Trajectron++'s train.py must be
able to import it (the pod sets PYTHONPATH to the repo root) without side effects.
"""
import numpy as np


def augment(scene):
    sa = np.random.choice(scene.augmented)
    sa.temporal_scene_graph = scene.temporal_scene_graph
    return sa

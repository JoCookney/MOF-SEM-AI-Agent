"""Portable checkpoint loading; no training and no pickle-based sklearn loading."""
import io
import json
from zipfile import ZipFile

import numpy as np
import torch

from .analysis import ZIF8UNet, CrystalMorphologyCNN, GEOMETRY_CLASSES


from .identity import IdentityClassifier


def load_model_bundle(engine, source):
    """Load an authorized bundle from a local path or bytes; validate before assignment."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    with ZipFile(source) as archive:
        required = ("refined_cnn_models.pt", "particle_identity_classifier.npz",
                    "model_manifest.json")
        for name in required:
            info = archive.getinfo(name)
            if info.file_size > 64 * 1024 * 1024:
                raise ValueError("Unexpectedly large model bundle entry.")
        manifest = json.loads(archive.read(required[2]))
        if (manifest.get("morphology_classes") != GEOMETRY_CLASSES
                or manifest.get("model_input_size") != 128
                or manifest.get("particle_identity_features") != 24
                or manifest.get("particle_identity_labels") != {"0": "Ceramic support", "1": "ZIF-8 crystal"}
                or manifest.get("identity_decision_threshold") != .5
                or manifest.get("segmentation_architecture") != "ZIF8UNet"
                or manifest.get("morphology_architecture") != "CrystalMorphologyCNN"):
            raise ValueError("Model manifest is incompatible with this release.")
        weights = torch.load(io.BytesIO(archive.read(required[0])),
                             map_location="cpu", weights_only=True)
        segmenter = ZIF8UNet()
        classifier = CrystalMorphologyCNN(num_classes=3)
        segmenter.load_state_dict(weights["segmentation_model"], strict=True)
        classifier.load_state_dict(weights["morphology_model"], strict=True)
        for model in (segmenter, classifier):
            if not all(torch.isfinite(t).all().item() for t in model.state_dict().values()):
                raise ValueError("Checkpoint contains non-finite parameters.")
            model.eval().to(engine.device)
        with np.load(io.BytesIO(archive.read(required[1])), allow_pickle=False) as f:
            identity = IdentityClassifier(f["scaler_mean"], f["scaler_scale"],
                                          f["coefficients"], f["intercept"], f["classes"])
    engine.refined_cnn_model = segmenter
    engine.refined_crystal_classifier = classifier
    engine.particle_identity_classifier = identity
    return manifest

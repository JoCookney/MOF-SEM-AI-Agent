"""Production inference extracted from notebook cells before STOP HERE.
No training, uploads, Colab or API activity takes place on import.
"""
import json
from datetime import datetime, timezone
from uuid import uuid4
from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.ndimage import gaussian_filter, distance_transform_edt
from skimage import morphology, measure
from skimage.feature import peak_local_max
from skimage.transform import resize

CNN_PATCH_SIZE = 128
MORPHOLOGY_INPUT_SIZE = 64
OVERLAP_THRESHOLD = 0.2
from .evidence import EvidenceStore, GEOMETRY_CLASSES

def calculate_nm_per_pixel(scale_bar_nm, scale_bar_pixels):
    """Calculate the SEM spatial calibration factor."""
    if not np.isfinite(scale_bar_nm):
        raise ValueError('Scale-bar length must be finite.')
    if not np.isfinite(scale_bar_pixels):
        raise ValueError('Pixel length must be finite.')
    if scale_bar_nm <= 0 or scale_bar_pixels <= 0:
        raise ValueError('Scale-bar lengths must be positive.')
    return scale_bar_nm / scale_bar_pixels

def pixels_to_nm(pixel_length, nm_per_pixel):
    """Convert a pixel-based length into nanometers."""
    pixel_length = np.asarray(pixel_length)
    if not np.all(np.isfinite(pixel_length)):
        raise ValueError('Pixel lengths must be finite.')
    if np.any(pixel_length < 0):
        raise ValueError('Pixel lengths cannot be negative.')
    if not np.isfinite(nm_per_pixel) or nm_per_pixel <= 0:
        raise ValueError('Invalid calibration factor.')
    return pixel_length * nm_per_pixel

def assess_mask_quality(mask, centre=None):
    mask = np.asarray(mask, dtype=bool)
    issues = []
    if mask.ndim != 2 or not mask.any():
        return {'status': 'Invalid', 'issues': ['Empty or invalid mask']}
    labels = measure.label(mask, connectivity=2)
    component_count = labels.max()
    if component_count > 1:
        issues.append('Multiple disconnected regions')
    touches_border = mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    if touches_border:
        issues.append('Particle intersects image boundary')
    if centre is not None:
        x, y = map(int, centre)
        if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]):
            issues.append('Foreground marker outside mask')
    props = measure.regionprops(mask.astype(np.uint8))[0]
    return {'status': 'Review required' if issues else 'No structural flags', 'component_count': int(component_count), 'area_px': int(props.area), 'solidity': float(props.solidity), 'issues': issues}

def segmentation_decision(structural_status, reference_status=None, human_verified=False):
    if structural_status == 'Invalid' or reference_status == 'Invalid':
        return {'decision': 'Reject', 'action': 'Repeat segmentation', 'report_allowed': False}
    if structural_status != 'No structural flags' or reference_status not in (None, 'Pass'):
        return {'decision': 'Review required', 'action': 'Inspect or correct particle boundaries', 'report_allowed': False}
    if human_verified:
        return {'decision': 'Human verified', 'action': 'Proceed with quantitative reporting', 'report_allowed': True}
    if reference_status == 'Pass':
        return {'decision': 'Development criteria met', 'action': 'Request annotation verification', 'report_allowed': False}
    return {'decision': 'Unverified', 'action': 'Request human review', 'report_allowed': False}

def measure_particle_morphology(mask, nm_per_pixel):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError('A 2D boolean mask is required.')
    if not mask.any():
        raise ValueError('The segmentation mask is empty.')
    if not np.isfinite(nm_per_pixel) or nm_per_pixel <= 0:
        raise ValueError('Spatial calibration must be positive and finite.')
    labels = measure.label(mask, connectivity=2)
    if labels.max() != 1:
        raise ValueError('The mask must contain one connected region.')
    props = measure.regionprops(labels)[0]
    um_per_pixel = nm_per_pixel / 1000
    area = props.area * um_per_pixel ** 2
    perimeter = props.perimeter * um_per_pixel
    return {'area_um2': float(area), 'equivalent_diameter_um': float(props.equivalent_diameter_area * um_per_pixel), 'feret_diameter_max_um': float(props.feret_diameter_max * um_per_pixel), 'perimeter_um': float(perimeter), 'aspect_ratio': float(props.axis_major_length / props.axis_minor_length) if props.axis_minor_length > 0 else None, 'circularity': float(4 * np.pi * area / perimeter ** 2) if perimeter > 0 else None, 'solidity': float(props.solidity), 'nm_per_pixel': float(nm_per_pixel), 'measurement_status': 'Provisional'}

def convolution_block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

class ZIF8UNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.enc1 = convolution_block(2, 16)
        self.enc2 = convolution_block(16, 32)
        self.enc3 = convolution_block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = convolution_block(64, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = convolution_block(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = convolution_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = convolution_block(32, 16)
        self.output = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)

def identify_particle_candidates(image, texture_percentile=30, min_distance=24, min_region_radius=7, max_candidates=80, crop_size=128):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError('A finite grayscale image is required.')
    smoothed = gaussian_filter(image, sigma=1.5)
    residual = image - smoothed
    local_texture = np.sqrt(gaussian_filter(residual ** 2, sigma=4))
    threshold = np.percentile(local_texture, texture_percentile)
    candidate_regions = local_texture <= threshold
    candidate_regions = morphology.binary_closing(candidate_regions, footprint=morphology.disk(4))
    candidate_regions = morphology.remove_small_objects(candidate_regions, min_size=80)
    distance_map = distance_transform_edt(candidate_regions)
    coordinates = peak_local_max(distance_map, min_distance=min_distance, threshold_abs=min_region_radius, exclude_border=crop_size // 2, num_peaks=max_candidates)
    records = []
    for i, (y, x) in enumerate(coordinates, start=1):
        records.append({'candidate_id': f'CAND_{i:03d}', 'x': int(x), 'y': int(y), 'region_distance_px': float(distance_map[y, x]), 'local_texture': float(local_texture[y, x]), 'verification_status': 'Unverified'})
    candidates = pd.DataFrame(records, columns=['candidate_id', 'x', 'y', 'region_distance_px', 'local_texture', 'verification_status'])
    return {'candidates': candidates, 'texture_map': local_texture, 'candidate_regions': candidate_regions, 'distance_map': distance_map}

def prepare_crystal_classification_input(image, mask, output_size=MORPHOLOGY_INPUT_SIZE):
    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    yy, xx = np.where(mask)
    if len(xx) == 0:
        raise ValueError('Empty crystal mask.')
    x0, x1 = (xx.min(), xx.max() + 1)
    y0, y1 = (yy.min(), yy.max() + 1)
    image_crop = image[y0:y1, x0:x1]
    mask_crop = mask[y0:y1, x0:x1]
    particle_values = image_crop[mask_crop]
    low, high = np.percentile(particle_values, [1, 99])
    normalized = np.clip((image_crop - low) / max(high - low, 1e-08), 0, 1)
    normalized[~mask_crop] = 0
    height, width = mask_crop.shape
    scale = (output_size - 8) / max(height, width)
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    resized_image = resize(normalized, (new_height, new_width), preserve_range=True, anti_aliasing=True)
    resized_mask = resize(mask_crop.astype(np.float32), (new_height, new_width), order=0, preserve_range=True, anti_aliasing=False) >= 0.5
    resized_image[~resized_mask] = 0
    canvas = np.zeros((2, output_size, output_size), dtype=np.float32)
    offset_y = (output_size - new_height) // 2
    offset_x = (output_size - new_width) // 2
    canvas[0, offset_y:offset_y + new_height, offset_x:offset_x + new_width] = resized_image
    canvas[1, offset_y:offset_y + new_height, offset_x:offset_x + new_width] = resized_mask.astype(np.float32)
    return canvas

class CrystalMorphologyCNN(nn.Module):

    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(convolution_block(2, 16), nn.MaxPool2d(2), convolution_block(16, 32), nn.MaxPool2d(2), convolution_block(32, 64), nn.MaxPool2d(2), nn.AdaptiveAvgPool2d((4, 4)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Linear(128, num_classes))

    def forward(self, x):
        features = self.features(x)
        return self.classifier(features)

def extract_particle_identity_features(image_patch):
    image_patch = np.asarray(image_patch, dtype=np.float32)
    if image_patch.shape != (128, 128):
        raise ValueError('Expected a 128 × 128 image patch.')
    low, high = np.percentile(image_patch, [2, 98])
    normalized = np.clip((image_patch - low) / max(high - low, 1e-08), 0, 1)
    residual = normalized - gaussian_filter(normalized, sigma=1.5)
    gradient_y, gradient_x = np.gradient(normalized)
    gradient_magnitude = np.sqrt(gradient_x ** 2 + gradient_y ** 2)
    features = []
    for radius in [4, 8, 16, 24]:
        region = np.s_[64 - radius:64 + radius + 1, 64 - radius:64 + radius + 1]
        local_image = normalized[region]
        local_residual = residual[region]
        local_gradient = gradient_magnitude[region]
        features.extend([float(local_image.mean()), float(local_image.std()), float(np.sqrt(np.mean(local_residual ** 2))), float(np.mean(np.abs(local_residual))), float(local_gradient.mean()), float(np.percentile(local_gradient, 90))])
    return np.asarray(features, dtype=np.float32)

class AnalysisEngine(EvidenceStore):
    """Per-session scientific evidence and model state."""
    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.refined_cnn_model = None
        self.refined_crystal_classifier = None
        self.particle_identity_classifier = None
        self.particle_identity_annotations = []



    def analyse_refined_particle_artifact(self, image_artifact_id, x, y, crop_size=128):
        artifact = self.get_artifact(image_artifact_id, expected_type='analysis_image')
        image = np.asarray(artifact['data'], dtype=np.float32)
        if image.ndim != 2 or not np.isfinite(image).all():
            raise ValueError('A finite grayscale SEM image is required.')
        if image.min() < 0 or image.max() > 1:
            raise ValueError('Image must be normalized to [0, 1].')
        if crop_size not in [128, 256]:
            raise ValueError('Supported crop sizes are 128 and 256 pixels.')
        x, y = (int(x), int(y))
        half = crop_size // 2
        x0, x1 = (x - half, x + half)
        y0, y1 = (y - half, y + half)
        if x0 < 0 or y0 < 0 or x1 > image.shape[1] or (y1 > image.shape[0]):
            raise ValueError('Target crop exceeds the SEM image boundary.')
        original_patch = image[y0:y1, x0:x1]
        model_patch = resize(original_patch, (128, 128), preserve_range=True, anti_aliasing=True).astype(np.float32)
        yy, xx = np.mgrid[:128, :128]
        marker = np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / (2 * 4 ** 2)).astype(np.float32)
        segmentation_input = np.stack([model_patch, marker])
        self.refined_cnn_model.eval()
        with torch.inference_mode():
            logits = self.refined_cnn_model(torch.from_numpy(segmentation_input).unsqueeze(0).to(self.device))
            predicted_mask = torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5
        source_mask = resize(predicted_mask.astype(np.float32), (crop_size, crop_size), order=0, preserve_range=True, anti_aliasing=False) >= 0.5
        full_mask = np.zeros(image.shape, dtype=bool)
        full_mask[y0:y1, x0:x1] = source_mask
        qc = assess_mask_quality(source_mask, centre=(half, half))
        morphology_prediction = {'prediction': 'Abstained', 'model_score': None, 'class_scores': None, 'verification_status': 'Unverified'}
        measurements = None
        if qc['status'] == 'No structural flags':
            classifier_input = prepare_crystal_classification_input(model_patch, predicted_mask)
            self.refined_crystal_classifier.eval()
            with torch.inference_mode():
                classification_logits = self.refined_crystal_classifier(torch.from_numpy(classifier_input).unsqueeze(0).to(self.device))
                scores = torch.softmax(classification_logits, dim=1)[0].cpu().numpy()
            predicted_class = int(np.argmax(scores))
            morphology_prediction = {'prediction': GEOMETRY_CLASSES[predicted_class], 'model_score': float(scores[predicted_class]), 'class_scores': {name: float(score) for name, score in zip(GEOMETRY_CLASSES, scores)}, 'verification_status': 'Unverified model prediction'}
            calibration = artifact['metadata'].get('nm_per_pixel')
            if calibration is not None:
                measurements = measure_particle_morphology(full_mask, nm_per_pixel=float(calibration))
        mask_artifact_id = self.register_artifact(data=full_mask.copy(), artifact_type='particle_mask', metadata={'image_id': artifact['metadata'].get('image_id'), 'method': 'Experimental fine-tuned CNN', 'centre': [x, y], 'crop_size': crop_size, 'bounds': [x0, x1, y0, y1], 'verification_status': 'Unverified', 'model_checkpoint': 'refined_cnn_models.pt'}, parent_id=image_artifact_id)
        decision = segmentation_decision(structural_status=qc['status'], human_verified=False)
        return {'image_artifact_id': image_artifact_id, 'mask_artifact_id': mask_artifact_id, 'centre': [x, y], 'crop_size': crop_size, 'quality_control': qc, 'morphology_prediction': morphology_prediction, 'measurements': measurements, 'decision': decision, 'limitations': ['Experimental morphology labels cover one crystal habit family.', 'Alternative crystal habits were represented by synthetic examples.', 'Model scores are not calibrated confidence estimates.', 'SEM projections do not uniquely establish 3D crystal geometry.', 'Human verification is required before scientific reporting.']}

    def analyse_refined_batch_artifact(self, image_artifact_id, max_candidates, crop_size=128):
        if not 1 <= max_candidates <= 80:
            raise ValueError('Candidate limit must be between 1 and 80.')
        if crop_size not in [128, 256]:
            raise ValueError('Unsupported crop size.')
        artifact = self.get_artifact(image_artifact_id, expected_type='analysis_image')
        image = artifact['data']
        detection = identify_particle_candidates(image, max_candidates=max_candidates, crop_size=crop_size)
        candidates = detection['candidates']
        if candidates.empty:
            raise ValueError("No candidate centres detected; analysis withheld.")
        records = []
        detailed_results = {}
        mask_data = {}
        for candidate in candidates.itertuples(index=False):
            candidate_id = candidate.candidate_id
            record = {'candidate_id': candidate_id, 'x': int(candidate.x), 'y': int(candidate.y), 'execution_status': 'error', 'structural_qc': 'Invalid', 'morphology_prediction': 'Abstained', 'model_score': None, 'mask_artifact_id': None, 'overlap_flag': False, 'verification_status': 'Unverified', 'report_allowed': False, 'error': None}
            try:
                result = self.analyse_refined_particle_artifact(image_artifact_id=image_artifact_id, x=int(candidate.x), y=int(candidate.y), crop_size=crop_size)
                detailed_results[candidate_id] = result
                prediction = result['morphology_prediction']
                record.update({'execution_status': 'success', 'structural_qc': result['quality_control']['status'], 'morphology_prediction': prediction['prediction'], 'model_score': prediction['model_score'], 'mask_artifact_id': result['mask_artifact_id']})
                if result['measurements'] is not None:
                    record.update(result['measurements'])
                mask = self.get_artifact(result['mask_artifact_id'], expected_type='particle_mask')['data']
                yy, xx = np.where(mask)
                if len(xx) > 0:
                    mask_data[candidate_id] = {'mask': mask, 'area': len(xx), 'bounds': (int(xx.min()), int(xx.max()) + 1, int(yy.min()), int(yy.max()) + 1)}
            except Exception as error:
                record['error'] = str(error)
            records.append(record)
        overlapping_ids = set()
        overlap_records = []
        for id_a, id_b in combinations(mask_data, 2):
            a = mask_data[id_a]
            b = mask_data[id_b]
            ax0, ax1, ay0, ay1 = a['bounds']
            bx0, bx1, by0, by1 = b['bounds']
            x0, x1 = (max(ax0, bx0), min(ax1, bx1))
            y0, y1 = (max(ay0, by0), min(ay1, by1))
            if x0 >= x1 or y0 >= y1:
                continue
            intersection = np.count_nonzero(a['mask'][y0:y1, x0:x1] & b['mask'][y0:y1, x0:x1])
            overlap_fraction = intersection / min(a['area'], b['area'])
            if overlap_fraction >= OVERLAP_THRESHOLD:
                overlapping_ids.update([id_a, id_b])
                overlap_records.append({'candidate_a': id_a, 'candidate_b': id_b, 'overlap_fraction': float(overlap_fraction)})
        for record in records:
            record['overlap_flag'] = record['candidate_id'] in overlapping_ids
            if record['execution_status'] != 'success':
                record['batch_qc'] = 'Reject'
            elif record['structural_qc'] != 'No structural flags' or record['overlap_flag']:
                record['batch_qc'] = 'Review required'
            else:
                record['batch_qc'] = 'Eligible for human verification'
        refined_measurements_df = pd.DataFrame(records)
        screened_records = [record for record in records if record['batch_qc'] == 'Eligible for human verification']
        morphology_counts = Counter((record['morphology_prediction'] for record in screened_records))
        summary = {'image_id': artifact['metadata'].get('image_id'), 'total_candidates': len(records), 'successful_analyses': sum((record['execution_status'] == 'success' for record in records)), 'quality_control_counts': dict(Counter((record['batch_qc'] for record in records))), 'overlapping_mask_pairs': len(overlap_records), 'screened_morphology_predictions': dict(morphology_counts), 'verified_measurements': 0, 'report_allowed': False, 'limitations': ['Candidate detection may favour larger smooth crystals.', 'Morphology predictions are not independently verified.', 'Experimental annotations cover one crystal habit family.', 'Predicted class frequencies are not validated population proportions.']}
        batch_artifact_id = self.register_artifact(data={'measurements': refined_measurements_df, 'particle_results': detailed_results, 'overlaps': pd.DataFrame(overlap_records)}, artifact_type='refined_batch_morphology_analysis', metadata=summary, parent_id=image_artifact_id)
        return {'batch_artifact_id': batch_artifact_id, **summary}





    def screen_refined_batch_identity(self, batch_artifact_id):
        batch = self.get_artifact(batch_artifact_id, expected_type='refined_batch_morphology_analysis')
        measurements = batch['data']['measurements']
        particle_results = batch['data']['particle_results']
        screening_records = []
        reviewed_locations = {(annotation['image_id'], tuple(annotation['centre'])): annotation for annotation in self.particle_identity_annotations if annotation['dataset_role'] == 'Training and development'}
        for row in measurements.itertuples(index=False):
            candidate_id = row.candidate_id
            result = particle_results.get(candidate_id)
            if result is None:
                screening_records.append({'candidate_id': candidate_id, 'x': int(row.x), 'y': int(row.y), 'model_identity_prediction': None, 'crystal_model_score': None, 'researcher_identity': None, 'researcher_label_match': 'Analysis failed', 'morphology_prediction': 'Abstained', 'mask_artifact_id': None, 'screening_status': 'Review required: analysis failure', 'report_allowed': False})
                continue
            image_artifact = self.get_artifact(result['image_artifact_id'], expected_type='analysis_image')
            mask_artifact = self.get_artifact(result['mask_artifact_id'], expected_type='particle_mask')
            image_id = image_artifact['metadata'].get('image_id')
            x0, x1, y0, y1 = mask_artifact['metadata']['bounds']
            source_patch = image_artifact['data'][y0:y1, x0:x1]
            if source_patch.shape == (128, 128):
                image_patch = source_patch.astype(np.float32)
            else:
                image_patch = resize(source_patch, (128, 128), preserve_range=True, anti_aliasing=True).astype(np.float32)
            features = extract_particle_identity_features(image_patch).reshape(1, -1)
            crystal_score = float(self.particle_identity_classifier.predict_proba(features)[0, 1])
            model_identity = 'ZIF-8 crystal' if crystal_score >= 0.5 else 'Ceramic support'
            researcher_identity = None
            researcher_label_match = 'No matching reviewed location'
            reviewed_annotation = reviewed_locations.get((image_id, tuple(result['centre'])))
            if reviewed_annotation is not None:
                reference_patch = np.asarray(reviewed_annotation['image_patch'], dtype=np.float32)
                if np.array_equal(reference_patch, image_patch):
                    researcher_identity = reviewed_annotation['identity_label']
                    researcher_label_match = 'Verified crop match'
                else:
                    researcher_label_match = 'Image patch mismatch'
            if researcher_identity == 'Ceramic support':
                screening_status = 'Excluded: researcher-confirmed support'
            elif researcher_label_match == 'Image patch mismatch':
                screening_status = 'Review required: annotation mismatch'
            elif row.batch_qc != 'Eligible for human verification':
                screening_status = 'Review required: segmentation'
            elif researcher_identity == 'ZIF-8 crystal':
                screening_status = 'Researcher-confirmed crystal candidate'
            elif model_identity == 'Ceramic support':
                screening_status = 'Review required: suspected support'
            else:
                screening_status = 'Provisional crystal candidate'
            screening_records.append({'candidate_id': candidate_id, 'x': int(row.x), 'y': int(row.y), 'model_identity_prediction': model_identity, 'crystal_model_score': crystal_score, 'researcher_identity': researcher_identity, 'researcher_label_match': researcher_label_match, 'morphology_prediction': row.morphology_prediction, 'screening_status': screening_status, 'mask_artifact_id': row.mask_artifact_id, 'report_allowed': False})
        screening_df = pd.DataFrame(screening_records)
        summary = {'batch_artifact_id': batch_artifact_id, 'image_id': batch['metadata']['image_id'], 'total_screened': len(screening_df), 'researcher_labels_matched': int(screening_df['researcher_identity'].notna().sum()), 'screening_counts': {str(key): int(value) for key, value in screening_df['screening_status'].value_counts().items()}, 'report_allowed': False, 'limitations': ['The identity classifier is preliminary.', 'Model scores are not calibrated confidence estimates.', 'Automated support predictions require researcher review.', 'Particle identity screening does not verify segmentation.']}
        screening_artifact_id = self.register_artifact(data=screening_df, artifact_type='particle_identity_screening', metadata=summary, parent_id=batch_artifact_id)
        return {'screening_artifact_id': screening_artifact_id, **summary}






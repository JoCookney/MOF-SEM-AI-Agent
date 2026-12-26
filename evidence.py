"""Artifact retention, applicability, explicit review and report generation.
These rules are independent of CNN inference and can be tested without PyTorch.
"""
from datetime import datetime, timezone
from uuid import uuid4
import json

GEOMETRY_CLASSES = ["Rhombic dodecahedron", "Truncated rhombic dodecahedron", "Cube"]


class EvidenceStore:
    def __init__(self):
        self.artifact_registry = {}

    def register_artifact(self, data, artifact_type, metadata=None, parent_id=None):
        if parent_id is not None and parent_id not in self.artifact_registry:
            raise ValueError('Parent artifact does not exist.')
        artifact_id = f'{artifact_type}_{uuid4().hex[:12]}'
        self.artifact_registry[artifact_id] = {'artifact_id': artifact_id, 'artifact_type': artifact_type, 'data': data, 'metadata': dict(metadata or {}), 'parent_id': parent_id, 'created_at': datetime.now(timezone.utc).isoformat()}
        return artifact_id


    def get_artifact(self, artifact_id, expected_type=None):
        if artifact_id not in self.artifact_registry:
            raise ValueError(f'Unknown artifact: {artifact_id}')
        artifact = self.artifact_registry[artifact_id]
        if expected_type is not None and artifact['artifact_type'] != expected_type:
            raise ValueError('Unexpected artifact type.')
        return artifact


    def inspect_refined_batch_artifact(self, batch_artifact_id):
        artifact = self.get_artifact(batch_artifact_id, expected_type='refined_batch_morphology_analysis')
        measurements = artifact['data']['measurements']
        review_candidates = measurements.loc[measurements['batch_qc'] != 'Eligible for human verification', 'candidate_id'].tolist()
        return {'batch_artifact_id': batch_artifact_id, **artifact['metadata'], 'candidates_requiring_review': review_candidates, 'analysis_repeated': False}


    def inspect_refined_batch_candidate(self, batch_artifact_id, candidate_id):
        artifact = self.get_artifact(batch_artifact_id, expected_type='refined_batch_morphology_analysis')
        data = artifact['data']
        measurements = data['measurements']
        selected = measurements.loc[measurements['candidate_id'] == candidate_id]
        if selected.empty:
            raise ValueError(f'Unknown candidate: {candidate_id}')
        record = json.loads(selected.to_json(orient='records'))[0]
        result = data['particle_results'].get(candidate_id)
        review_reasons = []
        if record['execution_status'] != 'success':
            review_reasons.append(record.get('error') or 'Analysis execution failed.')
        if record['overlap_flag']:
            review_reasons.append('Potentially overlapping particle segmentation.')
        if result is not None:
            review_reasons.extend(result['quality_control']['issues'])
        return {'batch_artifact_id': batch_artifact_id, 'candidate_id': candidate_id, 'centre': [record['x'], record['y']], 'batch_qc': record['batch_qc'], 'mask_artifact_id': record['mask_artifact_id'], 'structural_quality_control': result['quality_control'] if result is not None else None, 'morphology_prediction': result['morphology_prediction'] if result is not None else None, 'review_reasons': review_reasons, 'verification_status': 'Unverified', 'report_allowed': False, 'analysis_repeated': False, 'limitation': 'Structural quality checks do not establish correct particle identity or boundary accuracy.'}


    def record_refined_candidate_review(self, batch_artifact_id, candidate_id, identity_verified, boundary_verified, researcher_morphology, calibration_verified, review_notes=''):
        valid_decisions = ['Yes', 'No', 'Uncertain']
        for decision in [identity_verified, boundary_verified, calibration_verified]:
            if decision not in valid_decisions:
                raise ValueError('Invalid researcher verification decision.')
        if researcher_morphology not in [*GEOMETRY_CLASSES, 'Other', 'Uncertain', 'Not a target crystal']:
            raise ValueError('Invalid researcher morphology label.')
        batch = self.get_artifact(batch_artifact_id, expected_type='refined_batch_morphology_analysis')
        result = batch['data']['particle_results'].get(candidate_id)
        if result is None:
            raise ValueError('Candidate evidence is unavailable.')
        if identity_verified == 'Yes':
            for artifact in self.artifact_registry.values():
                if artifact['artifact_type'] == 'particle_identity_screening' and artifact['parent_id'] == batch_artifact_id:
                    screen = artifact['data']
                    excluded = screen.loc[(screen['candidate_id'] == candidate_id) &
                        (screen['screening_status'] == 'Excluded: researcher-confirmed support')]
                    if not excluded.empty:
                        raise ValueError('Researcher-confirmed support cannot be approved as a crystal.')

        selected = batch['data']['measurements'].loc[batch['data']['measurements']['candidate_id'] == candidate_id].iloc[0]
        report_allowed = bool(identity_verified == 'Yes' and boundary_verified == 'Yes' and (calibration_verified == 'Yes') and (result['quality_control']['status'] == 'No structural flags') and (not selected['overlap_flag']) and (result['measurements'] is not None) and (researcher_morphology != 'Not a target crystal'))
        verified_measurements = None
        if report_allowed:
            verified_measurements = {**result['measurements'], 'measurement_status': 'Researcher verified'}
        model_prediction = result['morphology_prediction']['prediction']
        review_record = {'batch_artifact_id': batch_artifact_id, 'candidate_id': candidate_id, 'mask_artifact_id': result['mask_artifact_id'], 'particle_identity_verified': identity_verified, 'segmentation_boundary_verified': boundary_verified, 'model_morphology_prediction': model_prediction, 'researcher_morphology_assessment': researcher_morphology, 'calibration_verified': calibration_verified, 'structural_quality_control': result['quality_control'], 'review_notes': review_notes, 'review_source': 'Explicit researcher assessment', 'review_status': 'Researcher reviewed', 'report_allowed': report_allowed, 'verified_measurements': verified_measurements}
        review_artifact_id = self.register_artifact(data=review_record, artifact_type='researcher_particle_verification', metadata={'candidate_id': candidate_id, 'report_allowed': report_allowed}, parent_id=batch_artifact_id)
        return {'review_artifact_id': review_artifact_id, **review_record}


    def inspect_researcher_verification(self, review_artifact_id):
        artifact = self.get_artifact(review_artifact_id, expected_type='researcher_particle_verification')
        return {'review_artifact_id': review_artifact_id, **artifact['data']}


    def inspect_particle_identity_screening(self, screening_artifact_id):
        artifact = self.get_artifact(screening_artifact_id, expected_type='particle_identity_screening')
        screening_df = artifact['data']
        excluded_df = screening_df[screening_df['screening_status'] == 'Excluded: researcher-confirmed support']
        confirmed_df = screening_df[screening_df['screening_status'] == 'Researcher-confirmed crystal candidate']
        provisional_df = screening_df[screening_df['screening_status'] == 'Provisional crystal candidate']
        review_df = screening_df[screening_df['screening_status'].str.startswith('Review required')]
        return {'screening_artifact_id': screening_artifact_id, 'batch_artifact_id': artifact['parent_id'], 'image_id': artifact['metadata']['image_id'], 'total_screened': int(len(screening_df)), 'researcher_confirmed_crystals': int(len(confirmed_df)), 'provisional_crystal_candidates': int(len(provisional_df)), 'excluded_support_candidates': int(len(excluded_df)), 'candidates_requiring_review': int(len(review_df)), 'confirmed_crystal_ids': confirmed_df['candidate_id'].tolist(), 'provisional_crystal_ids': provisional_df['candidate_id'].tolist(), 'excluded_support_ids': excluded_df['candidate_id'].tolist(), 'review_candidate_ids': review_df['candidate_id'].tolist(), 'report_allowed': False, 'analysis_repeated': False, 'limitations': ['Automated particle identity predictions remain provisional.', 'Researcher-confirmed support is excluded from crystal characterization.', 'Confirmed crystal identity does not verify segmentation accuracy.', 'Candidate detection completeness has not been established.', 'Candidate counts are not validated population measurements.']}


    def generate_verified_scientific_report(self, batch_artifact_id, screening_artifact_id):
        batch = self.get_artifact(batch_artifact_id, expected_type='refined_batch_morphology_analysis')
        screening = self.get_artifact(screening_artifact_id, expected_type='particle_identity_screening')
        if screening['parent_id'] != batch_artifact_id:
            raise ValueError('Identity screening and batch analysis do not match.')
        screening_df = screening['data']
        batch_measurements = batch['data']['measurements']
        if screening_df['candidate_id'].duplicated().any() or set(screening_df['candidate_id']) != set(batch_measurements['candidate_id']):
            raise ValueError('Identity screening does not cover the expected candidates.')
        screening_records = screening_df.set_index('candidate_id').to_dict(orient='index')
        excluded_support = set(screening_df.loc[screening_df['screening_status'] == 'Excluded: researcher-confirmed support', 'candidate_id'])
        latest_reviews = {}
        for artifact in self.artifact_registry.values():
            if artifact['artifact_type'] == 'researcher_particle_verification' and artifact['parent_id'] == batch_artifact_id:
                review = artifact['data']
                latest_reviews[review['candidate_id']] = {'review_artifact_id': artifact['artifact_id'], **review}
        review_records = []
        verified_measurement_records = []
        for candidate_id, review in latest_reviews.items():
            screening_record = screening_records[candidate_id]
            mask_matches = review['mask_artifact_id'] == screening_record['mask_artifact_id']
            reporting_allowed = bool(candidate_id not in excluded_support and mask_matches and (review['particle_identity_verified'] == 'Yes') and (review['segmentation_boundary_verified'] == 'Yes') and (review['calibration_verified'] == 'Yes') and (review['report_allowed'] is True) and (review['verified_measurements'] is not None))
            if candidate_id in excluded_support:
                reporting_decision = 'Excluded: researcher-confirmed ceramic support'
            elif review['particle_identity_verified'] == 'No':
                reporting_decision = 'Excluded: researcher-rejected target identity'
            elif not mask_matches:
                reporting_decision = 'Blocked: segmentation evidence mismatch'
            elif reporting_allowed:
                reporting_decision = 'Approved'
            else:
                reporting_decision = 'Blocked: incomplete or unsuccessful verification'
            review_records.append({'candidate_id': candidate_id, 'review_artifact_id': review['review_artifact_id'], 'mask_artifact_id': review['mask_artifact_id'], 'identity_screening_status': screening_record['screening_status'], 'identity_verified': review['particle_identity_verified'], 'boundary_verified': review['segmentation_boundary_verified'], 'model_morphology': review['model_morphology_prediction'] if candidate_id not in excluded_support and review['particle_identity_verified'] != 'No' else None, 'researcher_morphology': review['researcher_morphology_assessment'] if candidate_id not in excluded_support and review['particle_identity_verified'] != 'No' else None, 'calibration_verified': review['calibration_verified'], 'report_allowed': reporting_allowed, 'reporting_decision': reporting_decision, 'review_notes': review['review_notes']})
            if reporting_allowed:
                verified_measurement_records.append({'candidate_id': candidate_id, 'review_artifact_id': review['review_artifact_id'], 'mask_artifact_id': review['mask_artifact_id'], **review['verified_measurements']})
        total_candidates = int(batch['metadata']['total_candidates'])
        report_summary = {'batch_artifact_id': batch_artifact_id, 'identity_screening_artifact_id': screening_artifact_id, 'image_id': batch['metadata']['image_id'], 'total_candidates': total_candidates, 'identity_screening_counts': {str(status): int(count) for status, count in screening_df['screening_status'].value_counts().items()}, 'excluded_support_candidates': len(excluded_support), 'excluded_support_ids': sorted(excluded_support), 'researcher_reviewed_candidates': len(latest_reviews), 'unreviewed_candidates': total_candidates - len(latest_reviews), 'approved_quantitative_measurements': len(verified_measurement_records), 'quantitative_reporting_allowed': len(verified_measurement_records) > 0, 'review_records': review_records, 'verified_measurements': verified_measurement_records, 'limitations': ['Researcher-confirmed ceramic support is excluded.', 'Particle identity confirmation alone is insufficient.', 'Rejected or uncertain boundaries are not reportable.', 'Quantitative reporting requires verified spatial calibration.', 'Approved measurements describe 2D SEM projections.', 'Candidate detection completeness has not been established.', 'Reviewed particles may not represent the entire population.', 'Morphology predictions do not independently establish crystallographic phase or three-dimensional geometry.']}
        report_artifact_id = self.register_artifact(data=report_summary, artifact_type='scientific_verification_report', metadata={'image_id': report_summary['image_id'], 'approved_measurements': len(verified_measurement_records)}, parent_id=batch_artifact_id)
        return {'report_artifact_id': report_artifact_id, **report_summary}


    def inspect_scientific_verification_report(self, report_artifact_id):
        artifact = self.get_artifact(report_artifact_id, expected_type='scientific_verification_report')
        report = artifact['data']
        review_decisions = []
        for review in report['review_records']:
            review_decisions.append({'candidate_id': review['candidate_id'], 'review_artifact_id': review['review_artifact_id'], 'identity_screening_status': review['identity_screening_status'], 'identity_verified': review['identity_verified'], 'boundary_verified': review['boundary_verified'], 'researcher_morphology': review['researcher_morphology'], 'calibration_verified': review['calibration_verified'], 'researcher_review_notes': review['review_notes'], 'report_allowed': review['report_allowed'], 'reporting_decision': review['reporting_decision']})
        approved_measurements = report['verified_measurements'] if report['quantitative_reporting_allowed'] else []
        return {'report_artifact_id': report_artifact_id, 'batch_artifact_id': report['batch_artifact_id'], 'identity_screening_artifact_id': report['identity_screening_artifact_id'], 'image_id': report['image_id'], 'total_candidates': report['total_candidates'], 'identity_screening_counts': report['identity_screening_counts'], 'excluded_support_ids': report['excluded_support_ids'], 'researcher_reviewed_candidates': report['researcher_reviewed_candidates'], 'approved_quantitative_measurements': report['approved_quantitative_measurements'], 'quantitative_reporting_allowed': report['quantitative_reporting_allowed'], 'review_decisions': review_decisions, 'verified_measurements': approved_measurements, 'limitations': report['limitations'], 'evidence_precedence': 'Initial automated identity screening and subsequent researcher verification are distinct workflow stages. A later explicit researcher confirmation supersedes an earlier provisional prediction. Confirmed support exclusions remain protected from quantitative crystal reporting.', 'report_type': 'Stored verification snapshot', 'analysis_repeated': False, 'verification_modified': False}


    def assess_sem_analysis_applicability(self, image_artifact_id, boundary_visibility, crop_suitability, crop_size=128):
        image_artifact = self.get_artifact(image_artifact_id, expected_type='analysis_image')
        valid_decisions = {'Yes', 'No', 'Uncertain'}
        if boundary_visibility not in valid_decisions:
            raise ValueError('Invalid boundary visibility assessment.')
        if crop_suitability not in valid_decisions:
            raise ValueError('Invalid crop suitability assessment.')
        if crop_size not in [128, 256]:
            raise ValueError('Unsupported crop size.')
        calibration = image_artifact['metadata'].get('nm_per_pixel')
        physical_crop_width_um = float(crop_size * calibration / 1000) if calibration is not None else None
        reasons = []
        if boundary_visibility != 'Yes':
            reasons.append('Complete individual crystal boundaries cannot be reliably inspected or remain uncertain.')
        if crop_suitability != 'Yes':
            reasons.append('Analysis window suitability has not been established.')
        analysis_allowed = len(reasons) == 0
        assessment = {'image_id': image_artifact['metadata']['image_id'], 'image_artifact_id': image_artifact_id, 'crop_size_px': crop_size, 'physical_crop_width_um': physical_crop_width_um, 'boundary_visibility': boundary_visibility, 'crop_suitability': crop_suitability, 'analysis_allowed': analysis_allowed, 'decision': 'Suitable for provisional individual-particle analysis' if analysis_allowed else 'Individual-particle analysis withheld', 'reasons': reasons, 'report_allowed': False, 'assessment_scope': 'Explicit visual applicability assessment; not automated out-of-distribution detection.'}
        assessment_artifact_id = self.register_artifact(data=assessment, artifact_type='analysis_applicability_assessment', metadata={'image_id': assessment['image_id'], 'analysis_allowed': analysis_allowed}, parent_id=image_artifact_id)
        return {'assessment_artifact_id': assessment_artifact_id, **assessment}


    def analyse_sem_with_applicability_gate(self, assessment_artifact_id, max_candidates=80):
        artifact = self.get_artifact(assessment_artifact_id, expected_type='analysis_applicability_assessment')
        assessment = artifact['data']
        if artifact['parent_id'] != assessment['image_artifact_id']:
            raise ValueError('Applicability assessment image mismatch.')
        if not assessment['analysis_allowed'] or assessment['boundary_visibility'] != 'Yes' or assessment['crop_suitability'] != 'Yes':
            return {'status': 'Analysis withheld', 'image_id': assessment['image_id'], 'reasons': assessment['reasons'], 'segmentation_performed': False, 'report_allowed': False}
        if self.refined_cnn_model is None or self.refined_crystal_classifier is None or self.particle_identity_classifier is None:
            raise ValueError('Load the portable trained model bundle first.')
        return self.analyse_refined_batch_artifact(image_artifact_id=assessment['image_artifact_id'], max_candidates=max_candidates, crop_size=assessment['crop_size_px'])


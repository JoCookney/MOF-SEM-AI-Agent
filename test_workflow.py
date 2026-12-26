import io
import json
import unittest
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from mof_sem.evidence import EvidenceStore
from mof_sem.project_io import report_zip, save_project, load_project
from mof_sem.agent import run_agent
from mof_sem.identity import IdentityClassifier


def fixture():
    e=EvidenceStore()
    image=e.register_artifact(np.zeros((128,128),np.float32),"analysis_image",
                              {"image_id":"SYNTH_TEST","nm_per_pixel":100.0})
    mask=e.register_artifact(np.ones((128,128),bool),"particle_mask",
                             {"bounds":[0,128,0,128]},image)
    result={"mask_artifact_id":mask,"quality_control":{"status":"No structural flags","issues":[]},
            "measurements":{"area_um2":12.5,"measurement_status":"Provisional"},
            "morphology_prediction":{"prediction":"Rhombic dodecahedron"}}
    measures=pd.DataFrame([{"candidate_id":"CAND_001","mask_artifact_id":mask,
                            "overlap_flag":False,"x":64,"y":64,
                            "execution_status":"success","batch_qc":"Eligible for human verification"}])
    batch=e.register_artifact({"measurements":measures,"particle_results":{"CAND_001":result},
                               "overlaps":pd.DataFrame()},
                              "refined_batch_morphology_analysis",
                              {"total_candidates":1,"image_id":"SYNTH_TEST"},image)
    screen=e.register_artifact(pd.DataFrame([{"candidate_id":"CAND_001","x":64,"y":64,
                  "screening_status":"Provisional crystal candidate","mask_artifact_id":mask}]),
                  "particle_identity_screening",{"image_id":"SYNTH_TEST"},batch)
    return e,{"image":image,"batch":batch,"screening":screen}


class TestScientificSafeguards(unittest.TestCase):
    def test_gate_blocks_without_model(self):
        e,a=fixture()
        decision=e.assess_sem_analysis_applicability(a["image"],"No","Uncertain")
        result=e.analyse_sem_with_applicability_gate(decision["assessment_artifact_id"])
        self.assertFalse(result["segmentation_performed"])
        self.assertFalse(result["report_allowed"])

    def test_approval_then_rejection_revokes_measurement(self):
        e,a=fixture()
        e.record_refined_candidate_review(a["batch"],"CAND_001","Yes","Yes",
                                         "Rhombic dodecahedron","Yes")
        r=e.generate_verified_scientific_report(a["batch"],a["screening"])
        self.assertEqual(r["approved_quantitative_measurements"],1)
        e.record_refined_candidate_review(a["batch"],"CAND_001","Yes","No",
                                         "Rhombic dodecahedron","Yes","Boundary missed bright facet.")
        r=e.generate_verified_scientific_report(a["batch"],a["screening"])
        self.assertEqual(r["approved_quantitative_measurements"],0)
        self.assertFalse(r["quantitative_reporting_allowed"])
        evidence=e.inspect_scientific_verification_report(r["report_artifact_id"])
        self.assertIn("bright facet",evidence["review_decisions"][0]["researcher_review_notes"])
        with ZipFile(io.BytesIO(report_zip(r))) as z:
            self.assertEqual(len(z.read("verified_measurements.csv").decode().splitlines()),1)

    def test_support_cannot_be_approved(self):
        e,a=fixture()
        e.get_artifact(a["screening"])["data"].loc[0,"screening_status"]="Excluded: researcher-confirmed support"
        with self.assertRaises(ValueError):
            e.record_refined_candidate_review(a["batch"],"CAND_001","Yes","Yes",
                                              "Cube","Yes")
        self.assertFalse(e.generate_verified_scientific_report(a["batch"],a["screening"])["quantitative_reporting_allowed"])

    def test_project_roundtrip(self):
        e,a=fixture()
        e.record_refined_candidate_review(a["batch"],"CAND_001","Yes","No",
                                         "Rhombic dodecahedron","Uncertain","α-alumina")
        restored,active=load_project(save_project(e.artifact_registry,a))
        self.assertEqual(a,active)
        r=EvidenceStore(); r.artifact_registry=restored
        np.testing.assert_array_equal(r.get_artifact(a["image"])["data"],e.get_artifact(a["image"])["data"])
        report=r.generate_verified_scientific_report(a["batch"],a["screening"])
        self.assertEqual(report["review_records"][0]["review_notes"],"α-alumina")
        self.assertFalse(report["quantitative_reporting_allowed"])

    def test_unavailable_calibration_blocks_reporting(self):
        e,a=fixture()
        e.get_artifact(a["batch"])["data"]["particle_results"]["CAND_001"]["measurements"]=None
        r=e.record_refined_candidate_review(a["batch"],"CAND_001","Yes","Yes","Cube","Yes")
        self.assertFalse(r["report_allowed"])


class TestAgent(unittest.TestCase):
    def test_general_mode_has_no_tools(self):
        class Fake:
            def create(self,**kwargs):
                assert "tools" not in kwargs
                return SimpleNamespace(status="completed",output=[],output_text="No.",usage=None)
        result=run_agent(SimpleNamespace(responses=Fake()),"test",None,"Can SEM establish phase?",
                         "General science",{})
        self.assertEqual(result["iterations"],1)
        self.assertEqual(result["trace"],[])

    def test_final_iteration_reserves_synthesis(self):
        e,a=fixture()
        class Fake:
            def __init__(self): self.calls=0
            def create(self,**kwargs):
                self.calls+=1
                if self.calls==1:
                    assert kwargs["tool_choice"]=="auto"
                    call=SimpleNamespace(type="function_call",name="inspect_scientific_verification_report",
                                         arguments="{}",call_id="call_test")
                    return SimpleNamespace(status="completed",output=[call],output_text="",usage=None)
                assert kwargs["tool_choice"]=="none"
                assert kwargs["input"][-1]["type"]=="function_call_output"
                return SimpleNamespace(status="completed",output=[],output_text="Report blocked.",usage=None)
        result=run_agent(SimpleNamespace(responses=Fake()),"test",e,"Can I report?",
                         "Experimental evidence",a,max_iterations=2)
        self.assertEqual(result["response"],"Report blocked.")
        self.assertEqual(result["trace"][0]["status"],"success")


class TestIdentity(unittest.TestCase):
    def test_portable_parameters_match_sklearn(self):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        rng=np.random.default_rng(42)
        x=rng.normal(size=(40,24)).astype(np.float32)
        y=np.arange(40)%2
        model=make_pipeline(StandardScaler(),LogisticRegression()).fit(x,y)
        scaler,clf=model.steps[0][1],model.steps[1][1]
        portable=IdentityClassifier(scaler.mean_,scaler.scale_,clf.coef_,clf.intercept_,clf.classes_)
        np.testing.assert_allclose(portable.predict_proba(x),model.predict_proba(x),rtol=1e-6,atol=1e-7)


if __name__=="__main__":
    unittest.main()

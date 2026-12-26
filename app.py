"""Local Streamlit application for researcher-supervised SEM analysis."""
from pathlib import Path
import hashlib
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from mof_sem.analysis import AnalysisEngine, GEOMETRY_CLASSES
from mof_sem.models import load_model_bundle
from mof_sem.project_io import report_zip, save_project, load_project

st.set_page_config(page_title="MOF SEM AI Agent", page_icon="🔬", layout="wide")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f5f7f8;}
[data-testid="stSidebar"] {background: #e7eef0;}
[data-testid="stMetric"] {background: white;border: 1px solid #dce5e9;padding:16px;border-radius:12px;}
.stTabs [data-baseweb="tab-list"] {gap:12px;}
.stTabs [data-baseweb="tab"] {font-weight:600;}
.block-container {max-width:1450px;padding-top:2rem;}
</style>
""", unsafe_allow_html=True)

if "engine" not in st.session_state:
    st.session_state.engine = AnalysisEngine()
    st.session_state.active = {}
    st.session_state.model_manifest = None
    st.session_state.report = None
    st.session_state.agent_response = None
    st.session_state.saved_project = None

engine = st.session_state.engine
active = st.session_state.active


def checkpoint():
    """Private local checkpoint after changes; no public upload."""
    payload = save_project(engine.artifact_registry, active)
    path = Path(".mof_sem_private")
    path.mkdir(exist_ok=True)
    name = active.get("image", "session")
    destination = path / f"{name}.zip"
    temp = destination.with_suffix(".tmp")
    temp.write_bytes(payload)
    temp.replace(destination)
    st.session_state.saved_project = str(destination)
    return payload


def persist():
    try:
        checkpoint()
    except Exception as exc:
        st.warning(f"Local checkpoint could not be saved: {exc}. Use Download project.")


def latest_review(candidate_id):
    return next((a["data"] for a in reversed(list(engine.artifact_registry.values()))
                 if a["artifact_type"] == "researcher_particle_verification"
                 and a["parent_id"] == active.get("batch")
                 and a["data"]["candidate_id"] == candidate_id), None)


def get_records():
    if not active.get("batch") or not active.get("screening"):
        return None, None
    return (engine.get_artifact(active["batch"], "refined_batch_morphology_analysis")["data"]["measurements"],
            engine.get_artifact(active["screening"], "particle_identity_screening")["data"])


def show_crop(row, image, include_mask=True):
    if pd.isna(row["mask_artifact_id"]) or row["mask_artifact_id"] is None:
        x, y = int(row["x"]), int(row["y"])
        h, w = image.shape
        st.image(image[max(0,y-64):min(h,y+64), max(0,x-64):min(w,x+64)],
                 caption="Candidate crop; segmentation unavailable", clamp=True, width=350)
        return
    mask_artifact = engine.get_artifact(row["mask_artifact_id"], "particle_mask")
    x0,x1,y0,y1 = mask_artifact["metadata"]["bounds"]
    crop = image[y0:y1,x0:x1]
    mask = mask_artifact["data"][y0:y1,x0:x1]
    if not include_mask:
        st.image(crop, caption="Source crop", clamp=True, width=350)
        return
    fig, axes = plt.subplots(1,3,figsize=(10,3.8))
    for ax, data, title in zip(axes, (crop,crop,mask),
                              ("Original SEM","Proposed boundary","Binary mask")):
        ax.imshow(data,cmap="gray",vmin=0,vmax=1)
        ax.set_title(title); ax.axis("off")
    if mask.any() and not mask.all():
        axes[1].contour(mask,levels=[.5],colors=["#00d9d4"],linewidths=1.4)
    st.pyplot(fig, clear_figure=True); plt.close(fig)


with st.sidebar:
    st.header("Session setup")
    st.caption("Local research prototype")
    if st.session_state.model_manifest:
        st.success("Trained models loaded")
    else:
        st.warning("Load your portable model ZIP")
    package = st.file_uploader("Trained model bundle", type="zip", key="model_bundle",
                               help="Use the ZIP exported in notebook Section 15.1.")
    default_bundle = Path("models/ZIF8_deployment_models.zip")
    if st.button("Load trained models", disabled=package is None and not default_bundle.exists()):
        try:
            with st.spinner("Loading model weights…"):
                st.session_state.model_manifest = load_model_bundle(
                    engine, package.getvalue() if package else default_bundle)
            st.success("Loaded. No retraining.")
        except Exception as exc:
            st.error(f"Model loading failed: {exc}")
    st.divider()
    st.subheader("Project persistence")
    st.caption("Private local checkpoints include SEM images, masks and reviews. Do not publish them without permission.")
    restore = st.file_uploader("Restore your own saved project", type="zip", key="project_restore")
    if st.button("Restore project", disabled=restore is None):
        try:
            registry, new_active = load_project(restore.getvalue())
            engine.artifact_registry = registry
            st.session_state.active = new_active
            st.session_state.report = None
            st.session_state.agent_response = None
            st.session_state.project_download = None
            st.session_state.saved_project = None
            st.rerun()
        except Exception as exc:
            st.error(f"Restore failed: {exc}")
    if active.get("image"):
        if st.button("Prepare project backup"):
            try:
                st.session_state.project_download = save_project(engine.artifact_registry, active)
            except Exception as exc:
                st.error(str(exc))
        if st.session_state.get("project_download"):
            st.download_button("Download prepared project", st.session_state.project_download,
                               file_name="MOF_SEM_project.zip", mime="application/zip")
    if st.session_state.saved_project:
        st.caption("Local checkpoint saved. Use Prepare project backup for a portable copy.")
    st.divider()
    st.caption("Predictions are provisional. Individual crystal measurements require explicit verification.")

st.title("MOF SEM AI Agent")
st.caption("SEM characterization • researcher-supervised verification • scientific evidence")
if active.get("image"):
    current_image = engine.get_artifact(active["image"],"analysis_image")
    st.markdown(f"**Active image:** {current_image['metadata']['filename']}")
else:
    current_image = None
    st.info("Load a model bundle and prepare an SEM image to begin.")

image_tab, particle_tab, review_tab, assistant_tab, report_tab = st.tabs(
    ["01  SEM analysis", "02  Particle inspection", "03  Verification",
     "04  AI assistant", "05  Reporting"])

with image_tab:
    st.subheader("Prepare and assess an SEM image")
    uploaded = st.file_uploader("Original SEM image", type=["png","jpg","jpeg","tif","tiff","bmp","webp"])
    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            with Image.open(io.BytesIO(raw_bytes)) as source:
                if source.width * source.height > 4_000_000:
                    raise ValueError("This prototype accepts images up to 4 megapixels.")
                raw = np.asarray(source.convert("L")).copy()
            h,w = raw.shape
            uid = hashlib.sha256(raw_bytes).hexdigest()[:12]
            st.caption(f"{w} × {h} pixels · {uploaded.name}")
            left,right = st.columns(2)
            with left:
                st.image(raw, caption="Original SEM and microscope annotations", use_container_width=True)
            with right:
                bottom = st.number_input("Last included image row (exclusive)", min_value=128,
                                         max_value=h,value=h,step=1,key=f"bottom_{uid}") if h>=128 else h
                prepared = raw[:int(bottom),:].astype(np.float32)/255
                st.image(prepared, caption="Selected analysis region", clamp=True,use_container_width=True)
            checked_region = st.checkbox("I checked that the analysis region excludes scale bars and annotations.",
                                         key=f"region_{uid}")
            calibration_available = st.checkbox("I have a measured SEM scale bar", key=f"cal_{uid}")
            nm = None
            if calibration_available:
                c1,c2,c3=st.columns(3)
                scale_um=c1.number_input("Scale bar length (µm)",min_value=0.0,value=0.0,step=1.0,key=f"um_{uid}")
                scale_px=c2.number_input("Measured span (pixels)",min_value=0.0,value=0.0,step=1.0,key=f"px_{uid}")
                if scale_um>0 and scale_px>0:
                    nm=scale_um*1000/scale_px
                    c3.metric("Provisional nm/pixel",f"{nm:.3f}")
                else:
                    c3.caption("Enter positive length and pixel span.")
            else:
                st.caption("Pixel-based analysis only; no calibrated quantitative measurements.")
            crop=st.selectbox("Analysis window (pixels)", [128,256],key=f"crop_{uid}")
            if nm:
                st.caption(f"Physical window width: {crop*nm/1000:.2f} µm")
            st.markdown("#### Applicability assessment")
            a,b=st.columns(2)
            visible=a.radio("Can you distinguish complete visible individual crystal boundaries?",
                            ["Uncertain","Yes","No"],key=f"vis_{uid}")
            suitable=b.radio("Is the selected analysis window large enough for individual crystals?",
                             ["Uncertain","Yes","No"],key=f"suit_{uid}")
            limit=st.slider("Maximum proposed candidates",1,80,80)
            if st.button("Assess and run frozen models",type="primary",
                         disabled=not checked_region or (calibration_available and nm is None)
                         or (visible=="Yes" and suitable=="Yes" and not st.session_state.model_manifest)):
                try:
                    raw_id=engine.register_artifact(raw.copy(),"raw_sem_image",
                                                    {"filename":uploaded.name})
                    image_id=engine.register_artifact(prepared.copy(),"analysis_image",
                        {"image_id":f"SEM_{uid}","filename":uploaded.name,"nm_per_pixel":nm,
                         "calibration_status":"Provisional" if nm else "Unavailable",
                         "annotation_strip_removed":True,
                         "model_bundle_format":"Section 15.1 portable bundle"},parent_id=raw_id)
                    assessment=engine.assess_sem_analysis_applicability(image_id,visible,suitable,int(crop))
                    active.clear(); active.update(image=image_id,assessment=assessment["assessment_artifact_id"])
                    st.session_state.report=None
                    st.session_state.agent_response=None
                    st.session_state.project_download=None
                    with st.spinner("Assessing applicability and running available models…"):
                        batch=engine.analyse_sem_with_applicability_gate(active["assessment"],int(limit))
                        if batch.get("status")=="Analysis withheld":
                            st.warning(batch["status"]+": "+"; ".join(batch["reasons"]))
                        else:
                            screen=engine.screen_refined_batch_identity(batch["batch_artifact_id"])
                            active.update(batch=batch["batch_artifact_id"],screening=screen["screening_artifact_id"])
                            st.success("Provisional analysis complete. Inspect the results below.")
                    persist()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Analysis unavailable: {exc}")
        except Exception as exc:
            st.error(f"Unable to read SEM image: {exc}")

    if active.get("assessment"):
        assessment=engine.get_artifact(active["assessment"])["data"]
        if not assessment["analysis_allowed"]:
            st.warning("Individual-particle analysis withheld: "+"; ".join(assessment["reasons"]))
    measures, screen = get_records()
    if screen is not None:
        img = engine.get_artifact(active["image"])["data"]
        st.markdown("#### Candidate screening")
        counts=screen["screening_status"].value_counts()
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Proposed centres",len(screen))
        c2.metric("Provisional crystals",int(counts.get("Provisional crystal candidate",0)))
        c3.metric("Flagged for review",int(screen["screening_status"].str.startswith("Review required").sum()))
        c4.metric("Detailed researcher reviews",sum(latest_review(x) is not None for x in screen.candidate_id))
        colors={"Provisional crystal candidate":"#00e4d8","Review required: suspected support":"#ff9b37",
                "Researcher-confirmed crystal candidate":"#75eb75","Excluded: researcher-confirmed support":"#fb5959"}
        fig,ax=plt.subplots(figsize=(11,7))
        ax.imshow(img,cmap="gray",vmin=0,vmax=1)
        for status,group in screen.groupby("screening_status"):
            ax.scatter(group.x,group.y,marker="x" if status.startswith("Excluded") else "o",
                       facecolors=colors.get(status,"#ffe66a") if status.startswith("Excluded") else "none",
                       edgecolors=colors.get(status,"#ffe66a"),label=status,s=45)
        ax.legend(loc="upper right",fontsize=7); ax.axis("off")
        st.pyplot(fig,clear_figure=True); plt.close(fig)
        st.caption("Centre proposals are not complete particle counts or validated population statistics.")

# All subsequent tabs use the same per-session evidence.
measures,screen=get_records()
image=engine.get_artifact(active["image"])["data"] if active.get("image") else None
with particle_tab:
    st.subheader("Inspect particle evidence")
    if screen is None:
        st.info("Complete an applicable SEM analysis first.")
    else:
        ordered=screen.set_index("candidate_id")
        choice=st.selectbox("Candidate",list(ordered.index),format_func=lambda x:f"{x} — {ordered.loc[x,'screening_status']}",
                            key=f"inspect_{active['batch']}")
        row=ordered.loc[choice]
        review=latest_review(choice)
        rejected=row["screening_status"]=="Excluded: researcher-confirmed support" or (review and review["particle_identity_verified"]=="No")
        show_crop(row,image,not rejected)
        st.write("**Initial identity screen:**",row["screening_status"])
        if review:
            st.write("**Latest researcher identity assessment:**",review["particle_identity_verified"])
        if rejected:
            st.warning("Excluded from crystal characterization.")
        else:
            evidence=engine.inspect_refined_batch_candidate(active["batch"],choice)
            st.write("**Provisional morphology:**", row["morphology_prediction"])
            st.write("**Structural QC:**",evidence["batch_qc"])
            if evidence["review_reasons"]:
                st.write(evidence["review_reasons"])
        st.dataframe(measures[["candidate_id","batch_qc","overlap_flag"]],hide_index=True,use_container_width=True)

with review_tab:
    st.subheader("Record researcher verification")
    if screen is None:
        st.info("Complete an applicable SEM analysis first.")
    else:
        ordered=screen.set_index("candidate_id")
        options=[i for i in ordered.index if pd.notna(ordered.loc[i,"mask_artifact_id"])
                 and ordered.loc[i,"screening_status"]!="Excluded: researcher-confirmed support"]
        if not options:
            st.warning("No candidates with stored reviewable masks.")
        else:
            choice=st.selectbox("Candidate to review",options,key=f"review_{active['batch']}")
            row=ordered.loc[choice]
            show_crop(row,image)
            old_review=latest_review(choice)
            if old_review:
                st.info(f"Previous assessment: identity {old_review['particle_identity_verified']}, boundary {old_review['segmentation_boundary_verified']}, calibration {old_review['calibration_verified']}.")
                st.write(old_review["review_notes"])
            with st.form(key=f"form_{active['batch']}_{choice}",clear_on_submit=True):
                a,b=st.columns(2)
                identity=a.selectbox("Target ZIF-8 crystal identity verified?",["Select…","Yes","No","Uncertain"])
                boundary=b.selectbox("Entire visible external boundary accurately captured?",["Select…","Yes","No","Uncertain"])
                shape=a.selectbox("Researcher-assessed morphology",["Select…"]+GEOMETRY_CLASSES+["Other","Uncertain","Not a target crystal"])
                calibration=b.selectbox("SEM spatial calibration independently checked?",["Select…","Yes","No","Uncertain"],
                                        help="Check pixel-to-length conversion against the original SEM scale bar.")
                notes=st.text_area("Review notes",placeholder="Experimental evidence, boundary defects and uncertainties")
                confirm=st.checkbox("I confirm these are my own researcher assessments.")
                submitted=st.form_submit_button("Save researcher verification",type="primary")
            if submitted:
                try:
                    if not confirm or "Select…" in (identity,boundary,shape,calibration):
                        raise ValueError("Complete all fields and explicitly confirm your assessment.")
                    if calibration=="Yes" and engine.get_artifact(active["image"])["metadata"].get("nm_per_pixel") is None:
                        raise ValueError("Spatial calibration is unavailable.")
                    if identity=="No" and shape!="Not a target crystal":
                        raise ValueError("A rejected target must be labeled 'Not a target crystal'.")
                    if identity=="Yes" and shape=="Not a target crystal":
                        raise ValueError("Resolve the contradictory identity and morphology decisions.")
                    result=engine.record_refined_candidate_review(active["batch"],choice,identity,boundary,shape,calibration,notes)
                    st.session_state.report=None
                    st.session_state.agent_response=None
                    st.session_state.project_download=None
                    persist()
                    st.success("Review saved. Quantitative reporting permitted: "+str(result["report_allowed"]))
                except Exception as exc:
                    st.error(str(exc))

with assistant_tab:
    st.subheader("Scientific AI assistant")
    st.caption("Choose a question mode. General questions do not retrieve experimental artifacts or literature.")
    mode=st.radio("Question mode",["General science","Experimental evidence","Literature research"],horizontal=True)
    with st.expander("API configuration"):
        key=st.text_input("OpenAI API key (or set OPENAI_API_KEY locally)",type="password")
        model=st.text_input("Model",value=os.getenv("OPENAI_MODEL","gpt-6.1-terra"))
    question=st.text_area("Scientific question",height=120)
    consent=st.checkbox("I authorize sending my question and relevant selected evidence to the configured API. No raw SEM image is sent by this assistant.")
    if st.button("Ask scientific agent",disabled=not (question.strip() and consent),type="primary"):
        try:
            from openai import OpenAI
            from mof_sem.agent import run_agent
            client=OpenAI(api_key=key or os.getenv("OPENAI_API_KEY"))
            with st.spinner("Retrieving evidence and preparing an answer…"):
                st.session_state.agent_response=run_agent(client,model,engine,question,mode,active)
        except Exception as exc:
            st.error(f"Agent request failed: {type(exc).__name__}. Check API credentials, model and connection.")
    if st.session_state.agent_response:
        result=st.session_state.agent_response
        st.markdown(result["response"] or "No final answer was returned. Check the execution status.")
        with st.expander("Execution trace and token usage"):
            st.write(result["status"],result["iterations"])
            st.json(result["trace"]); st.json(result["usage"])

with report_tab:
    st.subheader("Verification-controlled scientific report")
    if screen is None:
        st.info("No applicable batch available.")
    else:
        if st.button("Generate latest scientific report",type="primary"):
            st.session_state.report=engine.generate_verified_scientific_report(active["batch"],active["screening"])
            persist()
        report=st.session_state.report
        if report:
            a,b,c=st.columns(3)
            a.metric("Screened candidates",report["total_candidates"])
            b.metric("Detailed reviews",report["researcher_reviewed_candidates"])
            c.metric("Approved measurements",report["approved_quantitative_measurements"])
            if not report["quantitative_reporting_allowed"]:
                st.warning("No approved quantitative measurements.")
            st.dataframe(pd.DataFrame(report["review_records"]),hide_index=True,use_container_width=True)
            if report["verified_measurements"]:
                st.dataframe(pd.DataFrame(report["verified_measurements"]),hide_index=True,use_container_width=True)
            st.download_button("Download scientific report",report_zip(report),
                               file_name="ZIF8_scientific_report.zip",mime="application/zip")
            st.caption("Approved measurements concern 2D projections only. Review and regenerate after changes.")

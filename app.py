from pathlib import Path
import json, os, sys
import streamlit as st
from PIL import Image

ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT/"src"))
from car_insurance_sba.schema import ClaimInput
from car_insurance_sba.pipeline import run_baseline_assessment

DAMAGE_CLASSES=["dent","scratch","crack","glass_shatter","lamp_broken","tire_flat"]
st.set_page_config(page_title="Car Insurance Claim Assessment",page_icon="🚗",layout="wide")
st.title("Explainable Multimodal Car Insurance Claim Assessment")
st.caption("Academic prototype • evidence support • simulated routing • not an insurance decision")

@st.cache_resource(show_spinner="Loading local segmentation model...")
def load_segmentation(checkpoint, architecture):
    from car_insurance_sba.inference.segmentation import SegmentationPredictor
    return SegmentationPredictor(checkpoint,architecture)

@st.cache_resource(show_spinner="Loading local GBERT model...")
def load_gbert(checkpoint):
    from car_insurance_sba.inference.gbert import GBertNERPredictor
    return GBertNERPredictor(checkpoint)

@st.cache_resource(show_spinner="Loading local multimodal fusion model...")
def load_fusion(checkpoint, calibration_json=None):
    from car_insurance_sba.inference.fusion import FusionPredictor
    return FusionPredictor(checkpoint, calibration_json)

with st.sidebar:
    st.header("Prototype status")
    st.info("Without local checkpoints this app uses a manual visual demo label and a German keyword baseline. All decisions route to human review.")
    st.write("CarDD images and weights are not bundled. Upload only an image you are authorised to use.")
    st.caption("Local optional model paths are read from SEGMENTATION_CHECKPOINT and GBERT_CHECKPOINT.")

left,right=st.columns([1,1])
with left:
    st.subheader("1. Customer evidence")
    uploaded=st.file_uploader("Upload one vehicle photograph",type=["jpg","jpeg","png","webp"])
    claim_id=st.text_input("Claim ID","DEMO-0001")
    description=st.text_area("German claim description","Die linke Tür meines Autos wurde zerkratzt.",height=110)
    visual_choice=st.selectbox("Manual visual label (used only when no segmentation checkpoint is configured)",["Not assessed"]+DAMAGE_CLASSES)
    submitted=st.button("Assess claim",type="primary",use_container_width=True)

if submitted:
    if uploaded is None: st.error("Please upload an image first.")
    elif not description.strip(): st.error("Please enter a German claim description.")
    else:
        image=Image.open(uploaded).convert("RGB")
        claim=ClaimInput(claim_id=claim_id.strip() or "DEMO-0001",description_de=description)
        visual=None; overlay=None; text_result=None; notes=[]
        seg_path=os.getenv("SEGMENTATION_CHECKPOINT")
        seg_arch=os.getenv("SEGMENTATION_ARCH","unet")
        if seg_path and Path(seg_path).is_file():
            try:
                prediction=load_segmentation(seg_path,seg_arch).predict(image)
                visual={"model_name":prediction["model_name"],"damage_detected":prediction["damage_detected"],"damage_classes":prediction["damage_classes"],"is_automated":True,"confidence":None,"notes":["Raw argmax output; not calibrated."]}
                mask=prediction["mask"].numpy()
                import numpy as np
                colored=np.zeros((mask.shape[0],mask.shape[1],3),dtype=np.uint8)
                colors={1:(240,80,60),2:(245,170,40),3:(80,160,240),4:(160,80,200),5:(70,180,120),6:(220,90,150)}
                for cls,color in colors.items(): colored[mask==cls]=color
                overlay=Image.fromarray(colored).resize(image.size)
            except Exception as exc:
                notes.append(f"Segmentation checkpoint could not run: {exc}")
        if visual is None:
            visual_choice_value=None if visual_choice=="Not assessed" else visual_choice
        else:
            visual_choice_value=None
        bert_path=os.getenv("GBERT_CHECKPOINT")
        if bert_path and Path(bert_path).is_dir():
            try: text_result=load_gbert(bert_path).predict(description)
            except Exception as exc: notes.append(f"GBERT checkpoint could not run: {exc}")
        fusion_result=None
        fusion_path=os.getenv("FUSION_CHECKPOINT")
        if fusion_path and Path(fusion_path).is_file():
            try: fusion_result=load_fusion(fusion_path,os.getenv("FUSION_CALIBRATION")).predict(image,description)
            except Exception as exc: notes.append(f"Fusion checkpoint could not run: {exc}")
        result=run_baseline_assessment(claim,image,visual_choice_value,automated_visual=visual,text_override=text_result,fusion_override=fusion_result)
        with right:
            st.subheader("2. Image evidence")
            st.image(image,caption=f"{image.width} × {image.height} px",use_container_width=True)
            st.json(result["image_quality"])
            if overlay is not None: st.image(overlay,caption="Predicted class mask overlay (not an explanation/attribution map)",use_container_width=True)
            st.subheader("3. Text extraction"); st.json(result["text_extraction"])
            st.subheader("4. Visual evidence"); st.json(result["visual_evidence"])
            st.subheader("5. Image-text comparison"); st.json(result["fusion"])
            st.subheader("6. Routing recommendation")
            st.warning("HUMAN REVIEW — automatic acceptance is disabled in this prototype.")
            st.json(result["decision"])
            if notes: st.warning("\n".join(notes))
            st.download_button("Download assessment JSON",json.dumps(result,indent=2,ensure_ascii=False),file_name=f"{claim_id or 'claim'}_assessment.json",mime="application/json")
        st.caption("Local segmentation, GBERT NER and fusion checkpoints can be loaded through environment variables. Fusion scores are uncalibrated. The routing engine always sends cases to human review. The routing engine never auto-accepts in this demo.")
else:
    with right:
        st.subheader("What this prototype can show")
        st.markdown("""
        - Upload a vehicle photograph and enter a German claim description.
        - Run basic image-quality checks.
        - Optionally load a local U-Net/DeepLabV3+ checkpoint through environment variables.
        - Optionally load a local GBERT NER checkpoint.
        - Compare extracted damage labels as a simple baseline.
        - Export a structured JSON assessment.

        **Not included as a validated capability:** trained cross-attention inference, calibrated confidence, real policy eligibility or automatic claim approval.
        """)

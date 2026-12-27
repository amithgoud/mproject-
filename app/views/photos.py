"""Standalone photo review. Never feeds the seam or line decision."""
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from views.common import strip

ROOT = Path(__file__).resolve().parents[2]


@st.cache_resource(show_spinner="Loading the garment encoder")
def _model():
    from pipelines.garments import encoder
    return encoder()


def render():
    strip("Garment Photos", "Experimental review of whole garments · independent of line mode")
    st.warning("Inspect both sides manually. These models miss damage and produce frequent false alarms. "
               "They cannot locate defects or assess open seams and tears.")
    st.write("Lay one garment flat in even light. Photograph the entire front, then the back, "
             "against a plain background. Keep people and identifying details out of the frame.")
    files = []
    for column, side in zip(st.columns(2), ["Front", "Back"]):
        with column:
            photo = st.file_uploader(side, type=["jpg","jpeg","png"], key="photo_"+side)
            if photo:
                try:
                    with Image.open(photo) as im:
                        if im.width*im.height > 50000000:
                            raise ValueError
                        im.verify()
                    st.image(photo.getvalue(), width=260)
                except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
                    st.error("Use a readable photo up to 50 megapixels.")
                    photo = None
            files.append(photo)
    needed = ["garments/holes.npz","garments/stains.npz","external_vision/dino/model.safetensors"]
    ready = all((ROOT/"artifacts"/name).is_file() for name in needed)
    if not ready:
        st.info("Local photo models unavailable. See docs/garments for setup and recorded results.")
    if st.button("Compare with reference garments",disabled=not ready or not all(files)):
        from pipelines.garments import rank_pair
        try:
            with st.spinner("Comparing both views"):
                ranks = rank_pair(_model(), *(f.getvalue() for f in files))
            for col,(name,rank) in zip(st.columns(2),ranks.items()):
                col.metric(name.title()+" · percentile", f"{rank:.1f}")
            st.caption("A rank of 90 means the score exceeds 90% of validation garments. "
                       "This rank does not measure the probability that damage is present.")
        except (ValueError, OSError) as e:
            st.error(str(e))
    st.subheader("What a high rank meant in testing")
    data = pd.read_csv(ROOT/"docs/garments/review.csv")
    for row in data[data.percentile==90].itertuples():
        st.write(f"**{row.target.title()}** · Of {row.reviewed} garments above the 90th percentile, "
                 f"{row.tp} had this label. Another {row.fn} affected garments fell below the cutoff.")
    st.caption("629 held-out second-hand garments from Nauman et al. · "
               "[Dataset](https://doi.org/10.5281/zenodo.13788681) · Phone-camera performance remains unverified.")

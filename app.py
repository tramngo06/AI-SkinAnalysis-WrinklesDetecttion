
import streamlit as st
import numpy as np
from PIL import Image
from model import load_model


# 1. Configure the website
st.set_page_config(
    page_title="AI Skin Analysis",
    page_icon="✨",
    layout="wide"
)


# 2. Load and cache the trained model
@st.cache_resource
def get_model():
    return load_model()


# 3. Wrinkle detection function
def analyze_wrinkles(image, threshold=0.3):

    unet_model = get_model()

    # Convert image to RGB
    image = image.convert("RGB")
    original = np.array(image)

    # Resize image
    resized = image.resize((256, 256))

    # Normalize image
    img_array = np.array(resized).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict wrinkle mask
    prediction = unet_model.predict(
    img_array, verbose=0
    )[0, :, :, 0]
    
    # Convert prediction to binary mask
    binary_mask = prediction >= threshold

    # Calculate wrinkle percentage
    wrinkle_percentage = (
        np.sum(binary_mask) / binary_mask.size
    ) * 100

    # Resize mask to original image size
    mask_image = Image.fromarray(
        binary_mask.astype(np.uint8) * 255
    ).resize(
        image.size,
        Image.Resampling.NEAREST
    )

    # Highlight wrinkles in green
    final_mask = np.array(mask_image) > 0
    overlay = original.copy()

    green = np.array([40, 255, 60])

    overlay[final_mask] = (
        0.5 * original[final_mask] + 0.5 * green
    ).astype(np.uint8)

    return (
        mask_image,
        Image.fromarray(overlay),
        round(float(wrinkle_percentage), 2)
    )


# 4. Website title and description
st.title("Wrinkles Detection App - AI Skin Analysis")

st.subheader("Wrinkles Detection using U-Net Model")

st.write(
    "Upload a facial image to detect wrinkle regions "
    "and visualize predicted wrinkle coverage."
)

st.divider()


# 5. Upload image
uploaded_file = st.file_uploader(
    "Upload a facial image",
    type=["jpg", "jpeg", "png"]
)


# 6. Analyze image
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        width=300
    )

    if st.button(
        "Analyze Wrinkles",
        type="primary"
    ):

        with st.spinner("Analyzing your image..."):

            mask, overlay, percentage = analyze_wrinkles(image)

        st.success("Analysis completed!")

        st.divider()

        # 7. Display results
        st.header("Analysis Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Wrinkle Mask")
            st.image(mask, use_container_width=True)

        with col3:
            st.subheader("Wrinkle Overlay")
            st.image(overlay, use_container_width=True)

        st.divider()

        st.metric(
            label="Predicted Wrinkle Coverage",
            value=f"{percentage:.2f}%"
        )

        st.caption(
            "Percentage of image pixels classified as wrinkles."
        )


# 8. Project information
st.divider()

st.markdown("""
### About This Project

This application uses a U-Net deep learning model to detect
and segment facial wrinkles.

The model was pretrained using weak wrinkle masks and
fine-tuned using manually annotated wrinkle masks.

The application identifies wrinkle regions, generates
segmentation masks, and calculates predicted wrinkle coverage.

This application is a research demonstration and is not
intended for medical diagnosis.
""")

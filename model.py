import tensorflow as tf
from huggingface_hub import hf_hub_download


# Load the fine-tuned U-Net model
def load_model():

    # Download trained model from Hugging Face
    model_path = hf_hub_download(
        repo_id="tramngo2003/WrinklesDetection",
        filename="unet_finetuned.keras",
        repo_type="model"
    )

    # Load model architecture and learned weights
    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    print("Fine-tuned U-Net loaded successfully!")

    return model

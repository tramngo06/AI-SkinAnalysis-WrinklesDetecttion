import keras
from keras import layers
from huggingface_hub import hf_hub_download

from keras_hub.src.models.swin_transformer.swin_transformer_image_classifier import (
    SwinTransformerImageClassifier
)


# 1. Build Swin-Tiny encoder
def build_swin_encoder():

    swin_model = SwinTransformerImageClassifier.from_preset(
        "hf://keras/swin_tiny_patch4_window7_224"
    )

    # Encoder features
    e1 = swin_model.backbone.get_layer("pos_drop").output
    e2 = swin_model.backbone.get_layer("stage_0").output
    e3 = swin_model.backbone.get_layer("stage_1").output

    # Bottleneck
    b = swin_model.backbone.get_layer("norm").output

    # Convert tokens into 2D feature maps
    e1 = layers.Reshape((56, 56, 96))(e1)
    e2 = layers.Reshape((28, 28, 192))(e2)
    e3 = layers.Reshape((14, 14, 384))(e3)
    b = layers.Reshape((7, 7, 768))(b)

    swin_encoder = keras.Model(
        inputs=swin_model.backbone.input,
        outputs=[e1, e2, e3, b],
        name="Swin_Tiny_Encoder"
    )

    return swin_encoder


# 2. Convolution block
def conv_block(x, filters):

    x = layers.Conv2D(
        filters, 3, padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    return x


# 3. Upsampling block
def upsample_block(x, filters, encoder_features):

    x = layers.Conv2DTranspose(
        filters, 3, strides=2, padding="same"
    )(x)

    x = layers.concatenate([x, encoder_features])

    x = conv_block(x, filters)
    x = conv_block(x, filters)

    return x


# 4. Build Swin-Tiny + U-Net
def build_swin_unet(swin_encoder, img_size, num_classes):

    inputs = layers.Input(shape=img_size)

    # Resize for Swin-Tiny
    x = layers.Resizing(224, 224)(inputs)

    # Encoder and bottleneck
    e1, e2, e3, b = swin_encoder(x)

    # Decoder with skip connections
    u = upsample_block(b, 256, e3)
    u = upsample_block(u, 128, e2)
    u = upsample_block(u, 64, e1)

    # Upsampling block 4
    u = layers.Conv2DTranspose(
        32, 3, strides=2, padding="same"
    )(u)

    u = conv_block(u, 32)
    u = conv_block(u, 32)

    # Upsampling block 5
    u = layers.Conv2DTranspose(
        32, 3, strides=2, padding="same"
    )(u)

    u = conv_block(u, 32)
    u = conv_block(u, 32)

    # Restore original resolution
    u = layers.Resizing(256, 256)(u)

    # Output segmentation mask
    outputs = layers.Conv2D(
        num_classes,
        1,
        padding="same",
        activation="sigmoid"
    )(u)

    model = keras.Model(
        inputs,
        outputs,
        name="Swin_Tiny_UNet"
    )

    return model


# 5. Load trained model
def load_model():

    # Rebuild encoder
    swin_encoder = build_swin_encoder()

    # Rebuild complete model
    swin_unet = build_swin_unet(
        swin_encoder=swin_encoder,
        img_size=(256, 256, 3),
        num_classes=1
    )

    # Download NEW trained weights from Hugging Face
    weights_path = hf_hub_download(
        repo_id="tramngo2003/WrinklesDetection",
        filename="swin_unet_finetuned_v2.weights.h5",
        repo_type="model"
    )

    # Load new fine-tuned weights
    swin_unet.load_weights(weights_path)

    print("Swin-Tiny + U-Net V2 loaded successfully!")

    return swin_unet

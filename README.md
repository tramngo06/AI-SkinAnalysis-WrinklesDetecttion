# AI-SkinAnalysis-WrinklesDetecttion
AI Skin Analysis · Facial Wrinkle Detection
Try the Streamlit demo · [View the notebook](AI_Skin_Analysis_Winkles_Detection.ipynb)

Upload a portrait to see where the model detects wrinkles. The demo highlights predicted wrinkles in green, displays a black-and-white mask, and reports the percentage of image pixels marked as wrinkles.
## How it works
This project explores whether a model can learn facial texture patterns from approximate labels before learning to trace wrinkles from hand-drawn masks. It compares two approaches to pixel-level segmentation.
- U-Net learns image features through convolutional layers. Skip connections help the decoder recover fine details.
- Swin-Tiny + U-Net pairs a pretrained transformer encoder with a convolutional decoder. The demo uses this model.
## Data and training
The notebook uses 2,000 portraits from the FFHQ wrinkle dataset. All have grayscale weak masks, and 1,000 also have manual annotations.
Stage	Target	Train	Validation	Test
Pretraining	Grayscale weak mask	1,620	180	—
Fine-tuning	Binary manual mask	800	100	100
The two stages reuse some portraits. The notebook excludes all 200 manual validation and test portraits from pretraining. It resizes images and masks to 256 × 256 pixels and stores pairs in TFRecords.
## Evaluation
Wrinkle intersection over union (IoU) measures how much the predicted and annotated wrinkle regions overlap. Correctly classified background pixels do not raise this score.

The notebook’s saved baseline U-Net run achieved 0.3411 mean wrinkle IoU and 0.4993 mean Dice on 100 manual validation images at a threshold of 0.5. These scores average individual image results. The Swin model pools pixel counts across images, so a direct ranking requires evaluating both models with the same method.
## Run the demo in Google Colab
1. Open the notebook and select a GPU runtime.
2. Mount Google Drive and set dataset_path to the folder containing swin_unet_finetuned.weights.h5.
3. Import TensorFlow, Keras, KerasHub, and the Swin classifier before building the encoder and decoder in Section 6. Use the Swin-Tiny + U-Net weights with the matching architecture.
4. Run the weight-loading cell in Section 7, then run the prediction function and Gradio cells in Section 8. You can skip training and dataset preparation for inference.
## Interpreting the output
The demo uses a threshold of 0.3. Coverage includes the entire resized image, so cropping, lighting, and background can change the percentage. It does not measure wrinkle severity or skin health.
## Author
Tram Thi Bich Ngo · M.S. in Data Analytics · University of Illinois Springfield

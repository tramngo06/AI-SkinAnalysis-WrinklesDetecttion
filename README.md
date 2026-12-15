# AI Skin Analysis – Facial Wrinkle Detection

An AI-powered skin analysis application that uses deep learning and computer vision to detect, segment, and visualize facial wrinkles from uploaded images.

## 🚀 Live Demo

[Try the Application](https://ai-skinanalysis-wrinklesdetecttion-rpybjx2q6xq7g4besozfda.streamlit.app/)

[Trained Model on Hugging Face](https://huggingface.co/tramngo2003/WrinklesDetection)

## 📌 Project Overview

This project explores the application of deep learning in the beauty and skincare industry by developing an automated facial wrinkle detection system.

The system analyzes facial images, identifies wrinkle regions through image segmentation, and generates visual results to help users understand the distribution of detected wrinkles.

## ✨ Features

- Upload and analyze facial images.
- Automatically detect facial wrinkles.
- Generate binary wrinkle segmentation masks.
- Highlight detected wrinkles in green.
- Calculate predicted wrinkle coverage percentage.
- Provide an interactive web application.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- KerasHub
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- Streamlit
- Hugging Face
- Google Colab

## 📊 Dataset

This project uses the [FFHQ Wrinkle Dataset](https://github.com/labhai/ffhq-wrinkle-dataset), which contains original facial images, weak wrinkle masks, and manually annotated wrinkle masks.
### Dataset Distribution

| Dataset | Training | Validation | Testing | Total |
|---------|----------|------------|---------|-------|
| Weak Masks | 1,620 | 180 | — | 1,800 |
| Manual Masks | 800 | 100 | 100 | 1,000 |

Manual validation and testing images were excluded from pretraining to prevent data leakage.

## Data Preprocessing

- Resize original images from 1024 × 1024 to 256 × 256.
- Normalize pixel values to the range [0, 1].
- Convert weak masks into grayscale continuous values.
- Convert manual masks into binary values.
- Store preprocessed image-mask pairs in TFRecord format.
- Build TensorFlow data pipelines for efficient training.

## Model Architecture

Two deep learning architectures were implemented to investigate facial wrinkle segmentation.

### 1. U-Net (Baseline)

A convolutional neural network designed for image segmentation.

- Convolutional encoder
- Max pooling layers
- Bottleneck
- Transposed convolutional decoder
- Skip connections
- Sigmoid output activation

### 2. Swin-Tiny + U-Net (Transfer Learning)

A hybrid architecture combining a pretrained Swin Transformer encoder with a U-Net decoder.

- Pretrained Swin-Tiny encoder
- Shifted-window self-attention
- Multi-scale feature extraction
- U-Net decoder
- Skip connections
- Sigmoid output activation

## ⚙️ Training Strategy

The project follows a two-stage training approach.

### Stage 1 – Pretraining

The model learns facial textures and wrinkle-like patterns by predicting weak wrinkle masks from original facial images.

### Stage 2 – Fine-Tuning

The pretrained model is further trained using manually annotated binary masks to improve wrinkle segmentation.

### U-Net Training Configuration

| Parameter | Pretraining | Fine-Tuning |
|-----------|-------------|-------------|
| Target | Weak Masks | Manual Masks |
| Task | Pixel-wise Regression | Binary Segmentation |
| Optimizer | Adam | Adam |
| Learning Rate | 0.001 | 0.00001 |
| Loss Function | MSE | Binary Cross-Entropy |
| Evaluation Metric | MAE | Wrinkle IoU |
| Batch Size | 8 | 8 |
| Image Size | 256 × 256 | 256 × 256 |

*This table describes the revised U-Net training configuration.*

## 📈 Model Evaluation

The following evaluation metrics are used to measure model performance.

| Metric | Purpose |
|--------|---------|
| Mean Squared Error (MSE) | Measure squared pixel prediction errors |
| Mean Absolute Error (MAE) | Measure average pixel prediction errors |
| Intersection over Union (IoU) | Measure overlap between predicted and actual wrinkle regions |
| Dice Score | Measure segmentation similarity |
| Precision | Measure the proportion of correctly predicted wrinkle pixels |
| Recall | Measure the proportion of actual wrinkle pixels detected |

Training and validation learning curves are analyzed to identify overfitting, underfitting, and model convergence.

## Application Deployment

The Swin-Tiny + U-Net model is integrated into an interactive web application using Streamlit.

### Application Workflow

1. Upload a facial image.
2. Resize and normalize the image.
3. Generate wrinkle probability predictions.
4. Apply a prediction threshold.
5. Generate a binary wrinkle mask.
6. Highlight detected wrinkles.
7. Calculate predicted wrinkle coverage.

### Application Output

- Original facial image
- Predicted wrinkle mask
- Highlighted wrinkle regions
- Predicted wrinkle coverage percentage

## Future Improvements

- Expand the training dataset.
- Implement additional data augmentation techniques.
- Investigate alternative loss functions.
- Optimize prediction thresholds.
- Improve segmentation performance across different skin tones and lighting conditions.
- Extend the application to detect other skin concerns.

## 📁 Project Notebook

[View the Jupyter Notebook](AI_Skin_Analysis_Winkles_Detection.ipynb)

## Disclaimer

This application was developed for educational and research purposes. Predicted wrinkle coverage represents the percentage of image pixels classified as wrinkles and should not be interpreted as a medical diagnosis or clinical assessment.

## Author

**Tram Thi Bich Ngo**

M.S. in Data Analytics  
University of Illinois Springfield

[GitHub](https://github.com/tramngo06)

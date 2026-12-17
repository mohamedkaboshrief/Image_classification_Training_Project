# Intel Image Classification: Custom CNN vs. Transfer Learning

A comparative image classification project using a custom Convolutional
Neural Network (CNN) and transfer learning with EfficientNetB0.

The goal is to classify natural scene images into six categories and
evaluate the difference between training a CNN from scratch and
fine-tuning a model pretrained on ImageNet.

## Dataset

This project uses the [Intel Image Classification
dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
from Kaggle.

The dataset contains six scene categories:

-   Buildings
-   Forest
-   Glacier
-   Mountain
-   Sea
-   Street

  Split        Number of images
  ---------- ------------------
  Training               14,034
  Test                    3,000
  Total                  17,034

All images were resized to **150 × 150** pixels. The training set was
split into training and validation subsets using an 80/20 stratified
split (`random_state=42`).

## Repository Structure

``` text
.
├── CNN_Project.ipynb
├── Transfer_Learning.ipynb
└── README.md
```

## 1. Custom CNN

The first notebook builds a convolutional neural network from scratch
using TensorFlow/Keras.

### Architecture

-   Input: `150 × 150 × 3`
-   Three convolutional blocks with **32, 64, and 128 filters**
-   Each block uses a `3 × 3` convolution, ReLU activation, MaxPooling,
    and Batch Normalization
-   Flatten layer
-   Dense layer with 128 units and ReLU activation
-   Dropout (`0.3`)
-   Output layer with 6 units and Softmax activation

### Training Configuration

-   Optimizer: Adam
-   Loss: Sparse Categorical Crossentropy
-   Batch size: 32
-   Maximum epochs: 15
-   Early stopping: monitors validation loss, patience 3, and restores
    the best weights
-   Pixel values normalized to `[0, 1]`

### Test Results

  Metric                 Result
  ---------------- ------------
  Test Accuracy      **79.47%**
  Test Loss          **0.6562**
  Macro F1-score       **0.80**

## 2. Transfer Learning with EfficientNetB0

The second notebook uses **EfficientNetB0** pretrained on ImageNet as
the feature extraction backbone.

### Architecture and Strategy

-   Input: `150 × 150 × 3`
-   Data augmentation:
    -   Random horizontal flip
    -   Random rotation (`0.1`)
    -   Random zoom (`0.1`)
-   EfficientNetB0 with ImageNet pretrained weights and
    `include_top=False`
-   Global Average Pooling
-   Dropout (`0.3`)
-   Dense output layer with 6 units and Softmax activation

Training was performed in two stages:

1.  **Feature extraction:** the pretrained EfficientNetB0 backbone was
    frozen while the classification head was trained.
2.  **Fine-tuning:** the backbone was unfrozen selectively; only the
    last 20 layers were made trainable, while Batch Normalization layers
    remained frozen. The model was then trained with a lower learning
    rate (`1e-5`).

The model contains **4,057,257 total parameters**, of which **7,686**
were trainable during the initial feature-extraction stage.

### Test Results

  Metric                 Result
  ---------------- ------------
  Test Accuracy      **91.87%**
  Test Loss          **0.2235**
  Macro F1-score       **0.92**

## 3. Model Comparison

Both models were evaluated on the same 3,000-image test set.

  Metric                  Custom CNN   EfficientNetB0 Transfer Learning
  --------------------- ------------ ----------------------------------
  Validation Accuracy         79.34%                             92.20%
  Test Accuracy               79.47%                         **91.87%**
  Test Loss                   0.6562                         **0.2235**
  Macro F1-score                0.80                           **0.92**

### Accuracy Improvement

Transfer learning improved test accuracy by approximately **12.40
percentage points** compared with the custom CNN.

### Per-Class F1-score

  Class         Custom CNN   EfficientNetB0
  ----------- ------------ ----------------
  Buildings           0.74         **0.92**
  Forest              0.94         **0.99**
  Glacier             0.76         **0.86**
  Mountain            0.74         **0.86**
  Sea                 0.80         **0.96**
  Street              0.80         **0.93**

## 4. Key Observations

-   EfficientNetB0 achieved higher test accuracy and a lower test loss
    than the custom CNN.
-   Transfer learning performed better across all six classes in terms
    of F1-score.
-   The largest F1-score improvements appeared in the Buildings and Sea
    categories.
-   The custom CNN achieved a reasonable baseline without relying on
    pretrained weights.
-   Fine-tuning the final layers of EfficientNetB0 improved the model
    beyond the initial frozen-backbone training stage.

## 5. Technologies Used

-   Python
-   TensorFlow
-   Keras
-   OpenCV
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   Jupyter Notebook

## 6. Conclusion

This project demonstrates two approaches to image classification:
building a CNN from scratch and applying transfer learning with a
pretrained EfficientNetB0 model.

On this dataset and experimental setup, EfficientNetB0 achieved **91.87%
test accuracy**, compared with **79.47%** for the custom CNN. The
results show the advantage of using pretrained visual features and
fine-tuning them for a target image classification task.

## How to Run

1.  Clone this repository.
2.  Download the [Intel Image Classification
    dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).
3.  Update the dataset paths in the notebooks to match your local
    environment.
4.  Install the required packages:

``` bash
pip install tensorflow opencv-python numpy matplotlib seaborn scikit-learn jupyter
```

5.  Open and run either notebook:

``` bash
jupyter notebook
```

------------------------------------------------------------------------

**Note:** Results are taken from the executed notebook outputs. Training
time is not reported because the notebooks do not provide a reliable
end-to-end timing measurement.

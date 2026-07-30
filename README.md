# AI-ML Assignment 9: Pet Image Classification using CNN

## Objective
To develop and evaluate a Convolutional Neural Network (CNN) model using TensorFlow/Keras to automate the binary classification of pet images into **Cats** and **Dogs**.

## Dataset
https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset

## Libraries Used
* Python 3.x
* TensorFlow / Keras
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Pillow (PIL)

## Methodology
1. **Data Understanding:** Explored raw image dimensions, directory layout, and target class distributions.
2. **Preprocessing:** Resized images to $128 \times 128$ pixels, normalized pixel intensities to $[0, 1]$, and generated split data streams ($80\%$ train, $20\%$ test).
3. **Model Design & Training:** Built a sequential 3-layer CNN architecture and trained it for $10$ epochs with the Adam optimizer and Binary Crossentropy loss.
4. **Evaluation:** Generated performance charts (Accuracy/Loss vs Epoch), Confusion Matrix, and calculated Precision, Recall, and F1-Score.

## CNN Architecture
* **Conv2D:** 32 filters, $3 \times 3$ kernel, ReLU activation
* **MaxPooling2D:** $2 \times 2$ pool size
* **Conv2D:** 64 filters, $3 \times 3$ kernel, ReLU activation
* **MaxPooling2D:** $2 \times 2$ pool size
* **Conv2D:** 128 filters, $3 \times 3$ kernel, ReLU activation
* **MaxPooling2D:** $2 \times 2$ pool size
* **Flatten**
* **Dense:** 128 units, ReLU activation
* **Dense (Output):** 1 unit, Sigmoid activation

## Conclusion
The Convolutional Neural Network successfully automates pet image classification into Cats and Dogs. Spatial feature hierarchies extracted by sequential convolution and pooling layers allow the network to learn low-level edges as well as high-level visual attributes without manual feature extraction. 

Compared to standard Artificial Neural Networks (ANNs), CNNs preserve 2D spatial structures while dramatically reducing parameter counts through weight sharing and local receptive fields. However, a key limitation of CNNs is their requirement for large amounts of labeled training data and higher computational resources during training compared to traditional statistical methods.
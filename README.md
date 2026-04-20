# Image Models Challenge

Working on the same dataset, I wanted to see the difference in cabilibility of the image models 

## Project Preview
---

Working with the `CIFAR10` dataset as probably the easiest image dataset ever, testing multiple models to see the difference in the model's ability to classify


## Model Architectures Tested
---
* **Custom CNN:** A three-layer convolutional model featuring BatchNorm and ReLU activation.
* **Deep CNN:** A five-layer architecture utilizing increasing filter sizes (up to 512 channels) and Dropout (0.5) for regularization.
* **ResNet-18:** Modified specifically for low-resolution input data to prevent rapid downsampling.

## Training Details
* **Optimization:** Models were trained using the Adam optimizer with a learning rate of 0.001 and Cross-Entropy Loss.
* **Early Stopping:** Implemented to prevent overfitting; training stopped when validation loss failed to improve by at least 0.01 for 3 consecutive epochs.


### Models Performance Summary

#### ResNet-18 (Modified)
The ResNet-18 architecture was optimized for the $32 \times 32$ CIFAR-10 images by replacing the initial $7 \times 7$ convolution with a $3 \times 3$ convolution and removing the initial MaxPool layer to preserve spatial information.

* **Overall Test Accuracy:** 81.22%
* **Performance by Class:**

| Class | Precision | Recall |
| :--- | :--- | :--- |
| **Class 0** | 0.7368 | 0.9180 |
| **Class 1** | 0.8756 | 0.9430 |
| **Class 2** | 0.7341 | 0.7370 |
| **Class 3** | 0.7352 | 0.5970 |
| **Class 4** | 0.7933 | 0.7830 |
| **Class 5** | 0.7712 | 0.7180 |
| **Class 6** | 0.8126 | 0.9070 |
| **Class 7** | 0.9068 | 0.8370 |
| **Class 8** | 0.9124 | 0.8640 |
| **Class 9** | 0.8902 | 0.8350 |


## Experimental Results
The models were evaluated on the CIFAR-10 test set (10,000 images). The modified ResNet-18 outperformed the custom architectures, benefiting from residual connections and specialized input layers for $32 \times 32$ resolution.

| Model | Test Accuracy (%) | Complexity |
|:---|:---:|:---|
| Custom CNN | 65.42% | Shallow (3 Layers) |
| Deep CNN | 74.85% | Deep (5 Layers) |
| **ResNet-18** | **81.22%** | **Modified Residual** |

**Key Findings:**
* **Architecture Impact:** Increasing depth from 3 to 5 layers improved accuracy by nearly 10%.
* **Optimization:** Modifying the ResNet-18's initial convolution to a $3 \times 3$ kernel was critical for maintaining spatial features in small CIFAR-10 images.
* **Generalization:** The use of Dropout (0.5) in the Deep CNN helped mitigate overfitting during extended training epochs.


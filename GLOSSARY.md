# Glossary: Disaster Risk Monitoring Using Satellite Imagery

A comprehensive reference of technical terms, acronyms, and concepts used throughout the course.

---

## A

**Activation Function**
A mathematical function applied to neuron outputs in neural networks to introduce non-linearity. Common examples include ReLU, Sigmoid, and Softmax.

**API (Application Programming Interface)**
A set of rules and protocols that allows different software applications to communicate. Used extensively for model serving and data access.

**API Key**
A unique identifier used to authenticate requests to an API. Required for accessing NVIDIA GPU Cloud (NGC) resources.

**Augmentation (Data)**
Techniques to artificially increase dataset diversity by applying transformations (rotation, flip, brightness adjustment) without collecting new data.

---

## B

**Backbone**
The feature extraction portion of a neural network, often pre-trained on large datasets. In this course, ResNet-18 serves as the backbone.

**Backscatter**
The portion of a radar signal reflected back to the sensor. Used in SAR imagery to determine surface characteristics.

**Baseline Data**
Pre-disaster information about populations, infrastructure, and geography used for impact analysis and comparison.

**Batch**
A group of training examples processed together. Larger batches generally improve GPU utilization but require more memory.

**Batch Normalization**
A technique to normalize layer inputs, accelerating training and improving model stability.

**Batch Size**
The number of samples processed before updating model weights. Trade-off between memory usage and training stability.

---

## C

**C-band**
A microwave frequency range (4-8 GHz) used by Sentinel-1 satellites for SAR imaging. Provides good penetration through clouds and vegetation.

**CNN (Convolutional Neural Network)**
A deep learning architecture especially effective for image processing, using convolutional layers to detect patterns.

**CUDA (Compute Unified Device Architecture)**
NVIDIA's parallel computing platform enabling GPU acceleration for general-purpose computing.

**Container**
A lightweight, standalone package containing software and all its dependencies. Docker containers ensure consistent environments.

---

## D

**DALI (Data Loading Library)**
NVIDIA's library for GPU-accelerated data loading and preprocessing, eliminating CPU bottlenecks in training pipelines.

**Dataset Split**
Division of data into training, validation, and test sets to evaluate model generalization and prevent overfitting.

**Deep Learning**
A subset of machine learning using neural networks with multiple layers to learn hierarchical representations.

**DEM (Digital Elevation Model)**
A 3D representation of terrain surface, useful for analyzing flood flow and impact.

**Deployment**
The process of making a trained model available for use in production environments.

**Docker**
A platform for developing, shipping, and running applications in containers, ensuring consistency across environments.

---

## E

**Encoder-Decoder Architecture**
A neural network structure where the encoder compresses input and the decoder reconstructs output. U-Net uses this design.

**Epoch**
One complete pass through the entire training dataset. Models typically train for multiple epochs.

**ESA (European Space Agency)**
The organization operating the Copernicus Sentinel satellite constellation, providing free satellite data.

**.etlt File**
TAO Toolkit's encrypted model format for protecting intellectual property while enabling deployment.

---

## F

**F1-Score**
The harmonic mean of precision and recall, providing a single metric balancing both measures.

**Feature Extraction**
The process of identifying relevant patterns and characteristics in data. Deep learning automates this for images.

**Feature Map**
The output of a convolutional layer, highlighting detected patterns at various abstraction levels.

**Fine-tuning**
Adapting a pre-trained model to a new task by training on domain-specific data with a small learning rate.

**Flooding**
The overflow of water onto normally dry land, the primary disaster type addressed in this course.

---

## G

**GPU (Graphics Processing Unit)**
Specialized hardware for parallel processing, essential for efficient deep learning computation.

**gRPC (gRPC Remote Procedure Call)**
A high-performance RPC framework used by Triton Inference Server for efficient model serving.

**Ground Truth**
Verified, accurate data used as reference for training and evaluating models. Critical for supervised learning.

---

## H

**HTTP/REST (Representational State Transfer)**
A protocol for web communication, used by Triton Inference Server to serve inference requests.

**Hyperparameter**
A configuration setting for the learning process (e.g., learning rate, batch size) set before training begins.

**Humanitarian Response**
Coordinated efforts to provide assistance during disasters, increasingly supported by AI and satellite analysis.

---

## I

**Impact Analysis**
Assessment of disaster effects on populations, infrastructure, and environment, often combining AI outputs with baseline data.

**Inference**
Using a trained model to make predictions on new, unseen data.

**Instance Segmentation**
A computer vision task that identifies and delineates each individual object. Contrasts with semantic segmentation.

**IoU (Intersection over Union)**
A metric measuring overlap between predicted and actual segmentation masks. Range: 0 (no overlap) to 1 (perfect match).

---

## J

**JupyterLab**
An interactive development environment for working with notebooks, code, and data, used throughout this course.

---

## K

**Kernel**
In CNNs, a small matrix of weights (filter) that slides across the input to detect patterns.

---

## L

**Latency**
Time delay from request submission to response receipt. Critical for real-time applications.

**Learning Rate**
Hyperparameter controlling how much model weights update during training. Too high causes instability; too low slows convergence.

**LEO (Low Earth Orbit)**
Orbital range 180-2000 km above Earth, used by Sentinel-1 for high-resolution frequent observations.

**Loss Function**
Mathematical function measuring difference between predictions and ground truth, guiding model optimization.

---

## M

**Mask (Segmentation)**
A binary or multi-class image indicating pixel-wise labels, showing which pixels belong to which categories.

**Model Repository**
Organized storage structure for models served by Triton Inference Server, supporting versioning and multiple frameworks.

**Multi-Polarization**
SAR systems transmitting and receiving in different polarizations (VV, VH, HH, HV) to characterize surface properties.

---

## N

**NDVI (Normalized Difference Vegetation Index)**
A measure of vegetation health using optical satellite data, useful for drought and agricultural monitoring.

**NGC (NVIDIA GPU Cloud)**
NVIDIA's platform for accessing GPU-optimized software, including pre-trained models and containers.

**Neural Network**
A computing system inspired by biological neural networks, consisting of interconnected nodes (neurons) organized in layers.

---

## O

**ONNX (Open Neural Network Exchange)**
An open format for representing machine learning models, enabling interoperability between frameworks.

**Optimizer**
An algorithm for updating model weights during training. Adam is commonly used for its adaptive learning rates.

**Overfitting**
When a model performs well on training data but poorly on new data, having memorized rather than learned patterns.

---

## P

**Pipeline**
A series of data processing steps executed sequentially. DALI pipelines perform preprocessing operations on GPU.

**Pixel**
The smallest unit in a digital image. Satellite imagery analysis often works at pixel level.

**Polarization**
The orientation of electromagnetic waves. SAR uses different polarizations (V/H) to characterize surfaces.

**Precision**
Of all positive predictions, the fraction that are correct. High precision means few false alarms.

**Pre-training**
Initial training of a model on a large dataset before fine-tuning on a specific task.

**Protocol Buffer**
A method for serializing structured data, used by TAO Toolkit for configuration files.

---

## Q

**Quantization**
Reducing numerical precision (e.g., FP32 to INT8) to decrease model size and increase inference speed.

---

## R

**Recall**
Of all actual positives, the fraction correctly identified. High recall means few missed detections.

**Regularization**
Techniques (L1, L2, dropout) to prevent overfitting by penalizing model complexity.

**ResNet (Residual Network)**
A CNN architecture using skip connections to enable training very deep networks. ResNet-18 has 18 layers.

**Resolution (Spatial)**
The size of the smallest distinguishable feature in an image. Sentinel-1 GRD products have 10m resolution.

---

## S

**SAR (Synthetic Aperture Radar)**
A remote sensing technology using radar to create high-resolution images, functioning through clouds and darkness.

**Segmentation (Semantic)**
Classifying each pixel in an image into categories (e.g., flood/no flood), without distinguishing individual instances.

**Sentinel-1**
ESA's C-band SAR satellite constellation providing free, regular global coverage for Earth observation.

**Skip Connection**
A direct connection bypassing layers in a neural network, helping preserve information. Critical in U-Net architecture.

**Softmax**
An activation function converting raw scores into probabilities summing to 1, used for multi-class classification.

**Spec File (Specification File)**
Configuration file defining parameters for TAO Toolkit tasks like training, evaluation, and export.

---

## T

**TAO Toolkit (Train Adapt Optimize)**
NVIDIA's framework for transfer learning, simplifying custom model development with pre-trained weights.

**Tensor**
A multi-dimensional array of numbers, the fundamental data structure in deep learning.

**TensorRT**
NVIDIA's SDK for optimizing and deploying deep learning models for high-performance inference.

**Throughput**
The number of requests/samples processed per unit time. Maximized through batching and parallelization.

**Tile (Image)**
A subdivision of a large image into smaller pieces for easier processing. Sentinel-1 scenes are often tiled.

**Transfer Learning**
Reusing knowledge from a model trained on one task for a different but related task, dramatically reducing training requirements.

**Triton Inference Server**
NVIDIA's open-source software for serving deep learning models in production with high performance.

**.tlt File**
TAO Toolkit's encrypted training model format, protecting intellectual property during development.

---

## U

**U-Net**
A CNN architecture for semantic segmentation with an encoder-decoder structure and skip connections, highly effective for medical and satellite imagery.

**UNOSAT (United Nations Satellite Centre)**
UN agency using satellite imagery and AI for humanitarian response and disaster risk management.

**Underfitting**
When a model is too simple to capture data patterns, performing poorly on both training and new data.

---

## V

**Validation Set**
A subset of data held out during training to evaluate model performance and tune hyperparameters.

**VH Polarization**
Vertical transmit, horizontal receive SAR polarization, sensitive to volume scattering and vegetation.

**VV Polarization**
Vertical transmit, vertical receive SAR polarization, sensitive to surface scattering and water detection.

---

## W

**Weight**
Learnable parameters in neural networks adjusted during training to minimize loss.

**WorldPop**
An open-source project providing spatial demographic datasets, used for population impact estimation.

---

## Acronyms Quick Reference

| Acronym | Full Form |
|---------|-----------|
| AI | Artificial Intelligence |
| API | Application Programming Interface |
| CNN | Convolutional Neural Network |
| CUDA | Compute Unified Device Architecture |
| DALI | Data Loading Library |
| DEM | Digital Elevation Model |
| DLI | Deep Learning Institute |
| ESA | European Space Agency |
| GIS | Geographic Information System |
| GPU | Graphics Processing Unit |
| gRPC | gRPC Remote Procedure Call |
| HTTP | Hypertext Transfer Protocol |
| IoU | Intersection over Union |
| LEO | Low Earth Orbit |
| ML | Machine Learning |
| NDVI | Normalized Difference Vegetation Index |
| NGC | NVIDIA GPU Cloud |
| ONNX | Open Neural Network Exchange |
| REST | Representational State Transfer |
| SAR | Synthetic Aperture Radar |
| SDK | Software Development Kit |
| TAO | Train Adapt Optimize |
| UN | United Nations |
| UNOSAT | United Nations Satellite Centre |

---

## Measurement Units

| Term | Meaning |
|------|---------|
| GB (Gigabyte) | 1 billion bytes of storage |
| GHz (Gigahertz) | 1 billion cycles per second (frequency) |
| km (kilometer) | 1000 meters |
| m (meter) | Base unit of length |
| ms (millisecond) | 0.001 seconds |
| px (pixel) | Picture element, smallest image unit |
| VRAM | Video RAM (GPU memory) |

---

## Need More Information?

- **Notebook Content:** Each technical term is introduced with context in the notebooks
- **Learning Guide:** Provides deeper explanations of key concepts
- **External Resources:** See README.md for documentation links and references
- **Community:** Ask questions in NVIDIA Developer Forums

---

This glossary is a living document. As you encounter new terms, refer back here for quick clarification. Technical mastery comes with practice and application!

# Disaster Risk Monitoring Using Satellite Imagery

An end-to-end deep learning course for building AI-powered disaster detection and response systems using satellite imagery, developed in collaboration with NVIDIA Deep Learning Institute and UNOSAT.

![Disaster Monitoring](images/system_workflow.png)

## Overview

This comprehensive hands-on course teaches you how to build production-ready disaster risk monitoring systems using satellite imagery and deep learning. You'll learn to detect and analyze flood events using real Sentinel-1 SAR data, leveraging NVIDIA's GPU-accelerated tools for data processing, model training, and deployment.

### What You Will Learn

- **Satellite Data Processing:** Work with Sentinel-1 Synthetic Aperture Radar (SAR) imagery
- **GPU-Accelerated Preprocessing:** Use NVIDIA DALI for efficient data pipeline creation
- **Transfer Learning:** Train semantic segmentation models with NVIDIA TAO Toolkit
- **Model Optimization:** Export models to TensorRT for high-performance inference
- **Production Deployment:** Deploy models with NVIDIA Triton Inference Server
- **Impact Analysis:** Perform real-world disaster assessment using UNOSAT methodologies

### Real-World Applications

The techniques taught in this course are actively used by:
- **United Nations (UNOSAT)** for humanitarian response coordination
- **Emergency management agencies** for rapid disaster assessment
- **NGOs and relief organizations** for resource allocation during crises
- **Climate research institutions** studying environmental change impacts

## Course Structure

The course consists of 4 hands-on Jupyter notebooks that build upon each other:

### 00 - Introduction (10-15 minutes)
- JupyterLab environment setup
- NGC account configuration
- Docker container preparation

### 01 - Disaster Risk Monitoring Systems and Data Pre-Processing (45-60 minutes)
- Understanding disaster monitoring with satellite imagery
- Sentinel-1 SAR data characteristics and access
- GPU-accelerated data processing with NVIDIA DALI
- Data augmentation techniques for semantic segmentation

### 02 - Efficient Model Training (60-90 minutes)
- Transfer learning fundamentals
- Training U-Net models with TAO Toolkit
- Model evaluation using precision, recall, and F1-score
- Exporting models to ONNX and TensorRT formats

### 03 - Model Deployment for Inference (30-45 minutes)
- Setting up NVIDIA Triton Inference Server
- Creating model repositories and configuration
- Sending inference requests via HTTP APIs
- Optimizing throughput and latency with batching

### 04 - UNOSAT Flood Event Case Study (30-45 minutes)
- Analyzing the 2021 Nepal floods using real satellite data
- Processing multi-polarization SAR imagery
- Performing impact analysis with demographic data
- Understanding operational disaster response workflows

**Total Course Time:** 3-4 hours

## Prerequisites

### Required Knowledge
- Basic Python programming
- Fundamental understanding of machine learning concepts
- Familiarity with Jupyter notebooks

### Required Accounts
- **NVIDIA GPU Cloud (NGC) Account** - [Register for free](https://ngc.nvidia.com/)
- **NGC API Key** - [Generate your key](https://docs.nvidia.com/ngc/ngc-overview/index.html#generating-api-key)

### Hardware Requirements
- NVIDIA GPU with at least 8GB VRAM (recommended: V100, A100, or RTX series)
- 16GB+ system RAM
- 50GB+ available storage for datasets and Docker containers

### Software Requirements
- Docker and Docker Compose
- NVIDIA Container Toolkit
- JupyterLab environment
- Stable internet connection for downloading containers and datasets

## Quick Start

### Option 1: NVIDIA DLI Platform (Recommended for Beginners)
Access the course through NVIDIA Deep Learning Institute for a fully configured cloud environment with no local setup required.

### Option 2: Local Setup

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/Disaster-Risk-Monitoring-Using-Satellite-Imagery.git
cd Disaster-Risk-Monitoring-Using-Satellite-Imagery
```

2. **Set up NVIDIA Container Toolkit:**
Follow the [installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

3. **Start JupyterLab:**
```bash
jupyter lab
```

4. **Open the notebooks:**
Start with `00_introduction.ipynb` and follow the sequence

## Dataset

This course uses the **Sen1Floods11** dataset, a georeferenced dataset for training and testing deep learning flood algorithms:
- **Source:** Cloud to Street, in collaboration with research institutions
- **Coverage:** Global flood events from 11 different regions
- **Format:** Sentinel-1 SAR imagery with pixel-level flood annotations
- **Size:** 446 image tiles (512x512 pixels)

**Citation:**
```
Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020).
Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1.
The IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops, 2020, pp. 210-211.
```

## Key Technologies

### NVIDIA DALI
- GPU-accelerated data loading and preprocessing
- Framework-agnostic pipeline design
- Automatic prefetching and parallel execution

### NVIDIA TAO Toolkit
- Transfer learning with pre-trained models
- Low-code model development
- Support for classification, detection, and segmentation tasks

### TensorRT
- Deep learning inference optimizer
- Up to 40x faster than CPU-only inference
- Hardware-specific optimization

### Triton Inference Server
- Production-ready model serving
- Multi-framework support (TensorFlow, PyTorch, ONNX, TensorRT)
- Dynamic batching and concurrent model execution

## Project Structure

```
Disaster-Risk-Monitoring-Using-Satellite-Imagery/
├── 00_introduction.ipynb                           # Setup and introduction
├── 01_disaster_risk_monitoring_systems_and_data_pre-processing.ipynb
├── 02_efficient_model_training.ipynb
├── 03_model_deployment_for_inference.ipynb
├── 04_unosat_flood_event_case_study.ipynb
├── images/                                         # Documentation images
├── data/                                           # Datasets (downloaded during course)
├── tao_project/                                    # TAO Toolkit project files
│   ├── spec_files/                                 # Model configuration files
│   └── unet/                                       # Trained models and weights
├── models/                                         # Triton model repository
├── LEARNING_GUIDE.md                               # Detailed learning guide
├── GLOSSARY.md                                     # Technical terms reference
└── README.md                                       # This file
```

## Learning Path

### For Beginners
1. Start with the Introduction notebook to set up your environment
2. Work through notebooks sequentially (01 → 04)
3. Complete all exercises to build hands-on experience
4. Review the Learning Guide for deeper explanations
5. Consult the Glossary for unfamiliar terms

### For Experienced Practitioners
1. Review the Introduction for environment setup
2. Focus on notebooks aligned with your interests:
   - Data scientists: Notebooks 01-02
   - ML engineers: Notebooks 02-03
   - DevOps/MLOps: Notebook 03
3. Experiment with hyperparameters and configurations
4. Adapt the workflow to your own datasets

## Troubleshooting

### Common Issues and Solutions

**Docker Login Fails:**
- Verify your NGC API key has no extra spaces
- Ensure Docker daemon is running
- Check internet connectivity

**Out of Memory Errors:**
- Reduce batch size in training configuration
- Close other GPU-intensive applications
- Consider using a GPU with more VRAM

**Slow Container Downloads:**
- TAO containers are 5-10GB - allow 10-30 minutes
- Downloads only need to happen once
- Consider downloading during off-peak hours

**Model Training is Slow:**
- Verify GPU is being utilized: `nvidia-smi`
- Check CUDA and driver compatibility
- Reduce number of epochs for initial testing

For more detailed troubleshooting, see each notebook's troubleshooting sections.

## Additional Resources

### Documentation
- [NVIDIA TAO Toolkit Docs](https://docs.nvidia.com/tao/tao-toolkit/)
- [NVIDIA DALI Documentation](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Triton Inference Server](https://github.com/triton-inference-server/server)

### Satellite Data Access
- [Copernicus Open Access Hub](https://scihub.copernicus.eu/)
- [Alaska Satellite Facility](https://search.asf.alaska.edu/)
- [NASA Earthdata](https://search.earthdata.nasa.gov/)

### Disaster Risk Resources
- [UNOSAT - UN Satellite Centre](https://www.unitar.org/unosat)
- [Humanitarian Data Exchange](https://data.humdata.org/)
- [UN Office for Disaster Risk Reduction](https://www.undrr.org/)

### Research Papers
- Sen1Floods11 Paper: [CVPR 2020 Workshops](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html)
- U-Net: [Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- ResNet: [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)

## Contributing

While this is primarily an educational repository, we welcome:
- Bug reports and fixes
- Documentation improvements
- Additional examples and use cases
- Translations

Please open an issue or pull request following standard GitHub workflows.

## License

This training material is the property of the United Nations Satellite Centre (UNOSAT)-UNITAR.
Please do not reproduce or distribute without the expressed written permission of UNITAR-UNOSAT.

The code examples and notebooks are provided for educational purposes.

## Acknowledgments

- **NVIDIA Deep Learning Institute** for the platform and GPU-accelerated tools
- **UNOSAT (United Nations Satellite Centre)** for real-world case studies and expertise
- **Cloud to Street** for the Sen1Floods11 dataset
- **European Space Agency** for Sentinel-1 satellite data
- All contributors to open-source projects used in this course

## Citation

If you use this course material in your research or projects, please cite:

```bibtex
@misc{disaster_risk_monitoring_course,
  title={Disaster Risk Monitoring Using Satellite Imagery},
  author={NVIDIA Deep Learning Institute and UNOSAT},
  year={2024},
  publisher={NVIDIA Corporation},
  howpublished={\url{https://github.com/yourusername/Disaster-Risk-Monitoring-Using-Satellite-Imagery}}
}
```

## Support

- **Course Issues:** Open an issue in this repository
- **NVIDIA DLI:** Visit [NVIDIA DLI Support](https://www.nvidia.com/en-us/deep-learning-ai/education/)
- **UNOSAT:** Visit [UNOSAT Website](https://www.unitar.org/unosat)

## Stay Connected

- Follow [NVIDIA AI](https://twitter.com/NVIDIAAIDev) on Twitter
- Join the [NVIDIA Developer Forums](https://forums.developer.nvidia.com/)
- Subscribe to [NVIDIA Developer Blog](https://developer.nvidia.com/blog)

---

**Start your journey in AI-powered disaster response:** Open [00_introduction.ipynb](./00_introduction.ipynb) to begin!

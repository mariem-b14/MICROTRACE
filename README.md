# 🧬 MICROTRACE AI
### AI-Assisted Bacterial Response Analysis Prototype

**Exploring the intersection of Biology, Artificial Intelligence, and Technology.**

---

## About the Project

MICROTRACE AI is an educational computational prototype inspired by my passion for biology and my interest in bridging the gap between technology and biological sciences.

The project explores **bacterial heteroresistance**: a phenomenon in which a bacterial population contains subpopulations with different levels of antibiotic susceptibility.

The motivation behind MICROTRACE is to explore how computational methods, image processing, and machine learning can contribute to the analysis of biological patterns.

## Project Objectives

- Explore the application of machine learning to biological data.
- Experiment with image processing techniques for microscopy images.
- Simulate bacterial morphology and movement through time-lapse visualization.
- Develop an interactive interface for exploring and visualizing analysis results.
- Investigate the potential of combining engineering and biological sciences.

## Features

**1. Microscopy Image Explorer**
- Upload microscopy images.
- Convert images to grayscale and apply Gaussian blur.
- Perform threshold-based image segmentation.
- Detect candidate objects using contour detection.
- Calculate geometric measurements such as area, dimensions, aspect ratio, and circularity.

**2. Time-lapse Simulation Lab**
- Generate illustrative bacterial morphology presets.
- Simulate movement and rotation.
- Visualize schematic population changes.
- Export generated animations as GIF files.

**3. AI-assisted Analysis**
- Generate synthetic biological measurements.
- Train a Logistic Regression classifier implemented using NumPy.
- Explore predicted response patterns.
- Visualize distributions and classification results.
- Export analysis results as CSV files.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computation and model implementation |
| Pandas | Data organization and analysis |
| Matplotlib | Data visualization |
| OpenCV | Image processing and contour detection |
| Pillow | Image manipulation and GIF generation |
| Streamlit | Interactive web application |
| GitHub | Source-code management |
| Streamlit Community Cloud | Application deployment |

## Methodology

The prototype combines three independent workflows:

**Image Processing:** Uploaded images are converted to grayscale, blurred, segmented using Otsu thresholding, and analyzed through contour detection. Geometric properties of detected objects are then calculated.

**Simulation:** A separate time-lapse module generates schematic representations of bacterial morphology and movement. These animations are illustrative, not experimental recordings.

**Machine Learning:** The analysis module generates 1,500 synthetic observations using two illustrative features: cell size and response measurements. The dataset is divided into 1,200 training observations and 300 testing observations.

A Logistic Regression classifier is implemented from scratch using NumPy, with feature standardization, gradient descent, and sigmoid-based probability calculations.

## Model Evaluation

The current prototype achieved **99.33% test accuracy** on its synthetic dataset.

**Important limitation:** The labels are artificially generated using a threshold applied to the response measurement, which is also one of the model's input features. Therefore, this accuracy reflects learning an artificial classification rule and must not be interpreted as performance on real bacterial samples.

No experimentally validated dataset or clinical evaluation is used.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/mariem-b14/MICROTRACE.git
cd MICROTRACE
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## Limitations and Future Development

MICROTRACE is an educational proof of concept and is not a diagnostic tool.

Future development could explore:
- Experimentally validated microscopy datasets.
- More advanced image segmentation and object detection.
- Improved biological feature extraction.
- Machine-learning evaluation using independent real-world data.
- Further investigation of bacterial response patterns.

## Acknowledgment

This project represents my exploration of interdisciplinary engineering, machine learning, and biological sciences.

It is a learning-oriented prototype developed through experimentation, research, and AI-assisted coding.

**MICROTRACE AI — Where Biology Meets Technology.**

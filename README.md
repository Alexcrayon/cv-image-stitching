# Image Stitching

An image stitching pipeline built from scratch in Python using OpenCV and NumPy. The program detects features across two input images, computes correspondences, estimates a homography via RANSAC, and blends the results into a single stitched output.


| FeatureMatch | Stitching |
|--------------|-----------|
| ![](./Screenshot1.png) | ![](./Screenshot2.png) |


## Features

- Harris corner detection for feature extraction
- Feature correspondence matching between image pairs
- Homography estimation using RANSAC for robust outlier rejection
- Forward and backward image warping
- Feathered blending for smooth transitions between stitched images
- Interactive step-by-step visualization of each pipeline stage


## Prerequisites

- Python 3.x
- NumPy
- OpenCV (`cv2`)

Install dependencies:

```bash
pip install numpy opencv-python
```

## Usage

Before running, open `ImageStitching.py` and set your input images on lines 6–7:

```python
image1 = cv2.imread('your_left_image.jpg')
image2 = cv2.imread('your_right_image.jpg')
```

Then run:

```bash
python imageStitch.py
```

### Controls

The pipeline is interactive and **must be executed in order**, as each step depends on the output of the previous one.

| Step | Key | Action |
|------|-----|--------|
| 1 | `h` | Detect Harris corners |
| 2 | `c` | Find feature correspondences and compute homography |
| 3 | `w` | Perform forward and backward warping |
| 4 | `s` | Show the final stitched result |
| — | `Esc` | Quit |

## How It Works

1. **Harris Corner Detection** — Identifies interest points in each image by analyzing local gradient structure.
2. **Correspondence Matching** — Matches detected features across image pairs based on descriptor similarity.
3. **Homography Estimation (RANSAC)** — Computes the projective transformation between images, using RANSAC to discard outlier matches.
4. **Warping & Blending** — Transforms images into a common coordinate frame and applies feathered blending to minimize visible seams.
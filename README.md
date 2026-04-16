# 🎨 AI Image Colorization App

Convert black & white images to color using deep learning!

## Project Structure

```
colorization-project/
├── app.py                              # Main Streamlit application
├── requirements.txt                    # Python dependencies
├── setup.py                           # Setup and model download script
├── README.md                          # This file
├── model/                             # Model files directory
│   ├── colorization_deploy_v2.prototxt
│   ├── colorization_release_v2.caffemodel
│   └── pts_in_hull.npy
└── sample_images/                     # Sample images for testing
```

## Prerequisites

- Python 3.8+
- pip (Python package manager)

## Installation

### 1. Clone or Download the Project
```bash
cd colorization-project
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv .venv

# Activate it
# On Windows:
.venv\Scripts\activate

# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Model Files
```bash
python setup.py
```

This will automatically download and place all required model files in the `model/` directory.

## Usage

Start the Streamlit app:
```bash
streamlit run app.py
```

Then open your browser to: **http://localhost:8501**

## How It Works

1. **Upload Image**: Select a black & white image (JPG, PNG, or JPEG)
2. **AI Processing**: The app uses a pre-trained deep neural network to colorize the image
3. **Download**: Save the colorized image to your computer

## Model Details

- **Framework**: OpenCV DNN (Caffe)
- **Model**: Pre-trained colorization network
- **Input Size**: 224x224 pixels
- **Output**: Full-color image matching input dimensions

## Performance Tips

- First run will be slower as the model loads into memory
- Streamlit caches the model, so subsequent uploads are faster
- Smaller images process faster

## Troubleshooting

### "Model files not found" Error
Run `python setup.py` to download model files.

### "Streamlit not found" Error
Make sure your virtual environment is activated, then run:
```bash
pip install -r requirements.txt
```

### Slow Performance
- Try uploading a smaller image
- Close other applications to free up memory
- The model requires ~500MB of RAM

## License

This project uses models from the official colorization research.
See original paper: [Colorization as a Proxy Task for Visual Understanding](https://arxiv.org/abs/1603.06393)

## Author

Created with Streamlit & OpenCV

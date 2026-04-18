# computer-vision-vqa

AI Visual Question Answering (VQA) system using Computer Vision and NLP. Users can upload an image and ask questions about it, and the AI model analyzes the image to generate accurate answers using deep learning models (BLIP).

## Setup

1. Create a virtual environment and activate it.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

## Run the web app

```powershell
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Optional training

If you want to train a custom classifier for your own image classes, create a folder structure like:

```
data\train\class_a\...
data\train\class_b\...
data\val\class_a\...
data\val\class_b\...
```

Then run:

```powershell
python train_classifier.py --data_dir data --epochs 5 --batch_size 16
```

This will save a fine-tuned ResNet50 checkpoint to `model/resnet50_finetuned.pth`.

## Notes

- `app.py` uses the BLIP VQA model for question answering.
- Image uploads are stored safely in `static/uploads`.
- Query history is saved to `history.db`.


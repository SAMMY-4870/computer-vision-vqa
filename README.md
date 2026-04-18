# Visual Question Answering Project

This project is a simple Flask app for uploading an image and asking a question about it.
It uses a deep learning Vision-Language model (`Salesforce/blip-vqa-base`) to generate answers and a ResNet classifier helper for optional image classification logic.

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

## Training a classifier

If you want to train a custom classification model for your own image classes, create a folder structure like:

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

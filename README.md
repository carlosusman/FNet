# facial-recognition-project

Face recognition built from scratch: a Siamese network with triplet loss trained on LFW (PyTorch), served by FastAPI, with a web frontend for images, videos and the webcam. YuNet is used only to detect and align faces.

## Folder structure

```
backend.py          FastAPI server
model.py            embedding network and triplet loss
train.ipynb         data exploration, preprocessing and training
test.py             verification, identification and plots
splits.csv          identity-disjoint train/val/test split
facenet_final.pt    weights and settings
face_detection_yunet_2023mar.onnx
frontend/           index.html, app.js, style.css
data/               dataset and face crops (not committed)
```

## Install (Windows PowerShell)

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train

1. Download LFW (deep funneled) into the project folder.
2. Run the preprocessing cells in `train.ipynb` to create `data/aligned` and `splits.csv`.
3. Run the training cells on a GPU (Google Colab was used). This produces `facenet_mixed.pt`.

## Test

```
python test.py
```

This reads `facenet_mixed.pt` and `data/aligned`, and writes `facenet_final.pt`.

## Run

```
uvicorn backend:app
```

Open http://127.0.0.1:8000. Enrol people under "Enrol and gallery", then use the Image, Video or Webcam tab. The gallery is stored locally in `gallery.json` and is not committed.

## Results (identities not seen in training)

| Metric | Value |
|---|---|
| Verification accuracy (threshold 1.03) | 0.910 |
| Verification AUC | 0.972 |
| Rank-1 identification, 119-person gallery, no threshold | 0.767 |
| Known faces correctly identified (threshold 0.64) | 0.547 |
| Unknown faces rejected | 0.823 |

## Limitations

The "Unknown" threshold trades recognition of known people against rejection of strangers. Results on webcam footage may differ from LFW.

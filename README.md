# HemaScope

![HemaScope](docs/banner.png)

**Offline AI that spots malaria and anaemia in a blood-smear photo, in about a second.**

Live app: https://hemascope-tau.vercel.app/

Malaria and anaemia are still confirmed by a trained person counting cells under a microscope, one slide at a time. HemaScope reads a photo of a stained thin blood smear, marks every malaria-infected red cell, works out parasitemia, names the shape of every red cell, and writes a report in English or Urdu. It runs entirely in the browser: no server, no upload, and no internet after the first visit.

Built for Banao Express (17–20 Dec 2026).

## Features

- **Malaria test**: finds red cells, white cells and *P. vivax*-infected red cells (all life stages); verdict positive / possible / negative with parasitemia.
- **Anaemia & thalassaemia test (beta)**: names 12 red-cell shapes (target cells, spherocytes, fragments, pale and small cells…) and flags patterns such as a thalassaemia / iron-deficiency pattern.
- **Shows its work**: boxes on every finding, dashed when uncertain, click for a close-up, before/after slider.
- **Whole-slide results**: several photos of one slide combine into one verdict.
- **Thorough check** (optional): test-time augmentation, 4 views per photo.
- **Batch analysis**: many samples at once, results table, CSV export.
- **Live microscope camera**: USB microscope cameras (or HDMI via a USB capture card) work as a webcam.
- **Encrypted worklist**: PIN lock, AES-256-GCM with a PBKDF2 key, auto-lock, encrypted backup file, trend per patient.
- **Reports**: English and Urdu, export to PDF.
- **Offline PWA**: service worker caches the app and models.
- **Onboarding tour** and honest reference slides showing where the AI agrees with experts and where it doesn't.

## Accuracy (held-out test images)

| Malaria (YOLO11n, BBBC041v1 test split, 120 images) | |
|---|---|
| Infected slides called positive | 85 / 115 (74%) |
| Infected-cell marks that are correct (precision) | 80.5% |
| Infected cells found (recall) | 61.5% |
| Red-cell detection (AP50) | 95.6% |
| False alarms on malaria-free slides | 3 / 5: too few slides to judge |

| Red-cell shapes (YOLO11n-cls, Chula RBC-12 test split by image) | |
|---|---|
| Shapes named correctly | 88.7% of 3,467 cells |
| Weakest shape | microcyte, 47% |

Speed: about 1–1.7 s per photo on an ordinary laptop, on the device.

## How it works

1. The photo is letterboxed to 1024 × 1024 and run through the YOLO11 detector with onnxruntime-web (WebAssembly).
2. Boxes are filtered per class and merged (NMS). A cell whose infected score passes the screening threshold is flagged even if "red cell" scored higher, so fewer infections are missed.
3. For the shape test, each red cell is cropped (1.4 × the median distance to its nearest neighbour, as in training), resized to 96 × 96 and classified in one batch.
4. Counts become a verdict, parasitemia, shape flags and a written report.

## Project layout

```
index.html, style.css, app.js   the whole app (plain HTML/CSS/JS, no build step)
sw.js, manifest.json, icon.svg  offline support and install
model/                          model.onnx, shapes.onnx, metrics, reference slides
train/train_malaria.ipynb       Colab notebook: malaria detector
train/train_shapes.ipynb        Colab notebook: red-cell shape classifier
```

Run locally: serve the folder with any static web server (for example `python -m http.server`) and open it in Chrome. The camera needs `https` or `localhost`.

Retrain: open a notebook in Google Colab with a T4 GPU and choose Run all. It downloads a zip with the model, metrics and reference slides; unzip it into `model/`.

## Data

- **BBBC041v1**: *P. vivax* thin blood smears, Broad Bioimage Benchmark Collection. Ljosa V, Sokolnicki KL, Carpenter AE, *Nature Methods* 9, 637 (2012).
- **Chula RBC-12**: red-blood-cell morphology dataset. Naruenatthanaset K. et al., 2021, Chulalongkorn University.

## Limits

Not validated on *P. falciparum*, sickle-cell or leukaemia slides. The shape test is beta and only reliable on smears like its training images. HemaScope is a screening aid for trained lab staff, **not a diagnosis**: every result should be confirmed by microscopy.

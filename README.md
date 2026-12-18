# HemaScope

Offline malaria screening for blood-smear photos, running entirely in the browser.

- A small YOLO11n detector finds red cells, white cells and malaria-infected red cells (*P. vivax*, all stages).
- It runs on the device with onnxruntime-web: no server, no upload, and it works offline after the first visit.
- Results: annotated slide, verdict, parasitemia, and a report in English or Urdu, saved as PDF.

Screening aid only, not a diagnosis.

## Layout

| Path | What it is |
| --- | --- |
| `index.html`, `style.css`, `app.js` | The whole app (no build step) |
| `sw.js`, `manifest.json` | Offline support and "add to home screen" |
| `model/` | `model.onnx`, `metrics.json`, `samples/` from the training notebook |
| `train/train_malaria.ipynb` | Google Colab notebook that trains and exports the model |

## Train the model

Open `train/train_malaria.ipynb` in Google Colab, pick a T4 GPU, Run all. Unzip the downloaded
`hemascope_model.zip` into `model/`.

## Run locally

Serve the folder with any static web server and open it, e.g. `npx serve .`.

## Data

BBBC041v1, Broad Bioimage Benchmark Collection (Ljosa et al., *Nature Methods* 2012).

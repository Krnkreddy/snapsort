<div align="center">

# SnapSort

**Image classification that knows when to ask a person**

[Live demo](https://krnkreddy.github.io/snapsort/) · [Notebook](notebooks/SnapSort.ipynb) · [Slides](deliverables/SnapSort_Presentation.pptx) · [Report](deliverables/SnapSort_Report.pdf)

[![Tests](https://github.com/Krnkreddy/snapsort/actions/workflows/ci.yml/badge.svg)](https://github.com/Krnkreddy/snapsort/actions/workflows/ci.yml)

<img src="results/screenshots/home.png" alt="SnapSort home page with a wall of CIFAR-10 photos" width="860">

</div>

SnapSort sorts photos into ten categories. It labels the ones it is sure about and sends the rest to a person. ResNet-18 scores **94.29%** on 10,000 test photos it had never seen. With the review rule on, it labels **87.6%** of them by itself and gets **98.6%** of those right.

The model runs inside the web page. There is no server, and photos never leave the device.

## Try it

| Classify a photo | Sort a batch |
|---|---|
| <img src="results/screenshots/predict.png" alt="A photo classified, with confidence bars and a heatmap"> | <img src="results/screenshots/batch.png" alt="Sixty photos sorted into bins and a review pile"> |

The site also has a ten-photo game against the model, interactive results, and a calculator that estimates monthly savings from your own staffing numbers.

To run it on your computer:

```bash
python -m http.server 8000 -d docs
```

Then open http://localhost:8000.

## Results

| Model | Design | Parameters | Validation | Test | Macro F1 |
|---|---|--:|--:|--:|--:|
| **ANN** | One hidden layer, 128 neurons | 394,634 | 53.88% | **52.70%** | 52.6% |
| **CNN** | Six convolution layers | 288,746 | 87.40% | **86.79%** | 86.7% |
| **ResNet-18** | Pretrained on ImageNet, fine-tuned | 11,181,642 | 95.46% | **94.29%** | 94.3% |

The project this one started from reports 96.22% for ResNet-18. It used 224 px inputs and picked its best epoch on the test set. SnapSort uses 128 px inputs so the model runs quickly in a browser, and keeps 5,000 photos back for validation.

<img src="results/figures/learning_curves.png" alt="Training and validation accuracy for the three models">

<table><tr>
<td width="50%"><img src="results/figures/confusion_matrix.png" alt="Confusion matrix for ResNet-18"></td>
<td width="50%"><img src="results/figures/heatmaps.png" alt="Heatmaps for six correct and six wrong predictions"></td>
</tr></table>

## How it works

```mermaid
flowchart LR
    A[CIFAR-10<br>60,000 photos] --> B[Split<br>45k / 5k / 10k]
    B --> C[Train<br>ANN, CNN, ResNet-18]
    C --> D[Validate<br>best epoch, confidence, cut-off]
    D --> E[Test once<br>10,000 photos]
    E --> F[Export<br>8-bit ONNX, 11 MB]
    F --> G{{Confident?}}
    G -->|yes| H[Label automatically]
    G -->|no| I[Ask a person]
```

- **The test set is used once.** The best epoch, the confidence scaling and the cut-off are all chosen on validation photos.
- **Confidence is calibrated** with temperature scaling, so the cut-off means something.
- **Heatmaps are exact.** ResNet-18 ends in average pooling and one linear layer, so the class activation map adds up to the class score.
- **The website's copy was tested too.** The compressed model scores 94.04% on the same 10,000 photos.

## Run the pipeline

Needs Python 3.12. A graphics card is optional.

```bash
python -m venv .venv
.venv\Scripts\activate          # on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m snapsort.data                       # download and split CIFAR-10
python -m snapsort.train --model ann
python -m snapsort.train --model cnn
python -m snapsort.train --model resnet18     # add --device dml for AMD or Intel graphics
python -m snapsort.evaluate                   # test-set results
python -m snapsort.export                     # ONNX files for the website
python -m snapsort.build_site
python -m snapsort.figures
python -m pytest
```

ResNet-18 was trained on a laptop graphics card (AMD RX 6500M) with DirectML. That needs its own environment on Windows: `pip install --pre torch-directml torchvision==0.19.1 scikit-learn`. Without a graphics card, expect hours, or lower the epochs with `--epochs`.

```
snapsort/        pipeline: data, models, train, evaluate, export, figures
docs/            the website (plain HTML, CSS and JavaScript)
notebooks/       the pipeline as an executed notebook
results/         metrics, logs, figures and screenshots
deliverables/    slides and final report
tests/           unit tests and checks on the published numbers
```

## Limits

- It knows ten classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. Anything else still gets one of those labels.
- It was trained on 32 × 32 photos of single, centred objects. Expect lower accuracy on your own photos.
- The savings calculator starts from assumed costs. Only the accuracy figures are measured.
- Each model was trained once, with one random seed.

## Credits

- Dataset: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), Alex Krizhevsky, 2009
- Starting point: [chaitanya1328/Image-classification](https://github.com/chaitanya1328/Image-classification), a ResNet-18 script that reports 96.22%. SnapSort is a new codebase that adds a validation split, two more models, calibration, heatmaps, tests and the website.
- Browser inference: [ONNX Runtime Web](https://onnxruntime.ai) (MIT). Fonts: Bricolage Grotesque and Figtree (OFL).

## Submitted by

| | |
|---|---|
| Name | K Ranga Nitheesh Kumar Reddy |
| Student ID | 25924050341 |
| Programme | PG, MBA-DS, 2025–2028 |
| University | KL (Deemed to be University), Centre for Distance & Online Education |
| Course | 22DS52E1OJ Live Project, instructor Dr. G. Muni Nagamani |

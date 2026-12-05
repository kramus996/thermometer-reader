# Thermometer paper reader

Read the highest activated Celsius value from a photograph of a blue-bordered temperature strip. The detector crops and orients the strip, recognises the printed scale with EasyOCR, and compares the brightness of the cells.

## CPU setup

Use 64-bit Python 3.12, pip and an ordinary CPU. No dedicated GPU, notebook, or GUI is needed. Create an isolated environment:

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\Activate.ps1` (Windows PowerShell). Then install PyTorch before the other dependencies:

```sh
# Linux or Windows (CPU wheels, no CUDA packages):
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
# macOS: use this instead of the line above:
# python -m pip install torch==2.7.1 torchvision==0.22.1

python -m pip install -r requirements.txt
```

Use one OpenCV wheel in the same environment: this project needs the headless one. EasyOCR downloads its English model files the first time a readable strip reaches the OCR stage. That requires internet access and a writable user cache. Subsequent runs use the cached files. CPU Linux is the tested configuration; macOS and Windows instructions are provided but were not run here.

## Run

```sh
python detect_temperature.py path/to/strip.jpg
python detect_temperature.py --help
python -m unittest discover -s tests -v
```

Or use the Python API:

```python
import cv2
from detect_temperature import detect_temperature

image = cv2.imread("strip.jpg")
temperature_c, warnings = detect_temperature(image)
```

The API accepts a nonempty, 8-bit, three-channel OpenCV BGR image. A failed detection returns `-1` with a diagnostic by default; keep the diagnostic to distinguish a failure from a literal −1 °C reading. The CLI prints warnings to standard error and exits with a nonzero status on failure.

## Thermax labels

This reader targets one blue vertical Thermax label at a time. Crop before/after comparisons or photos with multiple labels to a single complete strip. SpotSee’s [Thermax product sheet](https://spotsee.io/wp-content/uploads/2021/02/Thermax-Labels-Product-Sheet-Rev-02-21.pdf#page=2) lists the five-level A scale as 37, 40, 43, 46 and 49 °C. The highest black cell indicates the highest rated threshold reached, not the current temperature or a precise peak. For example, black cells at 37 and 40 with a light cell at 43 indicate that the 40 °C threshold changed and the 43 °C threshold did not. A uniformly light strip gives no activated threshold.

## Assumptions and limitations

- The detector assumes the **left-hand scale is Celsius**, rows are evenly spaced, and the **darkest** cells indicate activation. Confirm this on your exact strip. The right-hand scale is not converted or cross-checked numerically.
- Fill the frame with the entire strip. Use even light, avoid flash glare, and keep the labels sharp. Large blue objects in the background, shadows, reflections, skew, and different strip designs can produce wrong readings or rejection.
- The number of cells is inferred from the labels, not a verified strip specification. If OCR misses the same labels on both scales, the inferred grid could still be wrong. Equally bright cells have no relative activation signal, so the detector reports no confident reading instead of assuming every cell is active.
- The detector was checked on a synthetic fixture and an illustrated Thermax A example, not on a dataset of in-service photographs. This does not establish field accuracy. Do not use this as a calibrated or safety-critical measurement tool.

To try the included synthetic example with real EasyOCR:

```sh
python detect_temperature.py examples/synthetic-strip.png
# Expected: 50 °C
```

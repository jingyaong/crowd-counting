# Crowd Counting with CSRNet

A computer vision coursework project that uses a pretrained CSRNet model to estimate the number of people in a still image. The Flask interface accepts image uploads and displays the predicted count alongside a density heatmap. A separate evaluation view compares predictions with annotated head counts and reports mean absolute error, mean squared error, and mean relative error.

## Run locally

Use Python 3.11. Place a trusted, compatible CSRNet PyTorch state dictionary named `weights.pth` in the project root. Supply your own checkpoint and test images.

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run:

```sh
python -m pip install -r requirements.txt
python -m flask --app app run
```

Open `http://127.0.0.1:5000/` to upload an image. An optional ShanghaiTech-style `.mat` annotation file lets the app show the labelled count next to the prediction. This prototype is intended for local use.

## Evaluation

Place matched `IMG_*.jpg` and `GT_IMG_*.mat` files in a `test/` folder in the project root. Open the app's metrics page and enter `test`, or run `csrnet.ipynb` from the project root in a Jupyter environment. The notebook's single-image example uses `IMG_7.jpg` and `GT_IMG_7.mat`.

A local notebook run with the project checkpoint on 10 ShanghaiTech Part B test images recorded a mean absolute error of **12.90 people**, a mean squared error of **253.70**, and a mean relative error of **16.17%**. These results describe that 10-image subset. The app and notebook use different image preprocessing settings.

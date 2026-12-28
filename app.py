from flask import Flask, request, render_template, url_for
import os
from werkzeug.utils import secure_filename
from csrnet import predict_and_visualize, calculate_metrics, natural_sort_key

app = Flask(__name__)

# Absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if 'image' not in request.files:
            return "No image uploaded", 400

        image_file = request.files['image']
        if image_file.filename == '':
            return "No selected file", 400

        filename = secure_filename(image_file.filename)
        image_path = os.path.join(UPLOAD_FOLDER, filename)
        image_file.save(image_path)

        gt_file = request.files.get('ground_truth')
        gt_path = None
        if gt_file and gt_file.filename != '':
            gt_filename = secure_filename(gt_file.filename)
            gt_path = os.path.join(UPLOAD_FOLDER, gt_filename)
            gt_file.save(gt_path)

        output_path, predicted, actual = predict_and_visualize(image_path, gt_path)
        output_filename = os.path.basename(output_path)

        return render_template("result.html",
                               output_image=output_filename,
                               predicted=predicted,
                               actual=actual)

    return render_template("index.html")

@app.route("/metrics", methods=["GET", "POST"])
def metrics():
    if request.method == "POST":
        folder_path = request.form.get("folder_path")
        if not folder_path:
            return "No folder path provided", 400
        folder_path = os.path.join(BASE_DIR, folder_path)
        if not os.path.exists(folder_path):
            return f"Folder '{folder_path}' does not exist.", 400

        image_paths = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.jpg')], key=natural_sort_key)
        gt_paths = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.mat')], key=natural_sort_key)
        if not image_paths or not gt_paths:
            return "No images or ground truth files found in the folder.", 400

        df, mae_total, mse_total, rel_error_total = calculate_metrics(image_paths, gt_paths)
        return render_template("metrics.html",
            table=df.to_html(classes='table table-striped', float_format="%.2f"),
            mae=f"{mae_total:.2f}",
            mse=f"{mse_total:.2f}",
            rel_error=f"{rel_error_total:.2f}")
    return render_template("metrics_upload.html")

if __name__ == "__main__":
    app.run(debug=True)

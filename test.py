from csrnet import predict_and_visualize

image_path = "uploads/IMG_1.jpg"
gt_path = "uploads/GT_IMG_1.mat"

# predict_and_visualize already saves the output and returns its path
output_path, predicted_count, actual_count = predict_and_visualize(image_path, gt_path)

print(f"Predicted Count: {predicted_count}")
print(f"Actual Count: {actual_count}")
print(f"Output saved to: {output_path}")

# Check if file exists
import os
if os.path.exists(output_path):
    print("✅ Output image successfully saved!")
else:
    print("❌ Output image not saved.")

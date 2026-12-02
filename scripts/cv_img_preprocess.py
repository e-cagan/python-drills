import cv2
import numpy as np


if __name__ == '__main__':
    # Read the image from filepath
    img = cv2.imread("checkpoints/persona-5-wallpaper.jpg")
    if img is None:
        print("Couldn't find the image.")
        exit()

    # Convert BGR (Opencv default) to RGB color space
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize the image
    img = cv2.resize(img, dsize=(800, 600))    # dsize -> WH / np.shape -> HW

    # Normalize the image
    img = np.array(img, dtype=np.float32)
    img /= 255

    # Change axes of the image
    img = np.transpose(img, axes=(2, 0, 1))    # HWC -> CHW

    # Add batch dimension to image
    img = np.expand_dims(img, axis=0)

    # Check out the shape, dtype, min and max values of the image
    print(f"Image shape: {img.shape}")
    print(f"Image dtype: {img.dtype}")
    print(f"Image min:   {img.min()}")
    print(f"Image max:   {img.max()}")
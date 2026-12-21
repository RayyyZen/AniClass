import cv2

def read_image_rgb(path):
    """Reads an image with OpenCV and converts it from BGR (OpenCV) to RGB (Matplotlib)."""
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
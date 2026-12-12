
import torch
import numpy as np
import cv2
import pandas as pd
import matplotlib
import PIL
import sklearn

print("===== ENVIRONMENT CHECK =====")

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Pillow:", PIL.__version__)
print("Scikit-learn:", sklearn.__version__)

print("CUDA available:", torch.cuda.is_available())

# Test PyTorch tensor operations
x = torch.tensor([10, 20, 30])
print("PyTorch tensor test:", x * 2)

print("\nALL TESTS COMPLETED SUCCESSFULLY!")

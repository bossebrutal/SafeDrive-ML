import numpy as np
from PIL import Image

mask = np.array(Image.open("dataset/masks/test/frame_0016.png"))
print("Unika värden i mask:", np.unique(mask))
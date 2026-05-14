from PIL import Image
import numpy as np
from predict import predict

img = Image.open("basic.png")
img = img.convert("L")
img_array = np.array(img)
output = predict(img_array)
print(output)

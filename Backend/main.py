from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import numpy as np
from predict import predict  # returns a NumPy array of probabilities

app = FastAPI()

@app.post("/predict")
async def predict_endpoint(image: UploadFile = File(...)):
    # read image bytes
    contents = await image.read()
    image = Image.open(io.BytesIO(contents)).convert("L")  # grayscale

    # convert to numpy array
    img_array = np.array(image)

    # call your model prediction function
    probs = predict(img_array)  # should return np.array

    # return as JSON
    return {"probabilities": probs.tolist()}
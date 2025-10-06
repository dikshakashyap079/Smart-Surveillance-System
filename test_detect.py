import requests

# Replace this with the path to your image
image_path = "test_1.jpg"

url = "http://127.0.0.1:8000/detect/"

with open(image_path, "rb") as f:
    files = {"file": f}
    response = requests.post(url, files=files)
    print(response.json())

import requests
import json

url = "http://127.0.0.1:5000/invocations"
headers = {"Content-Type": "application/json"}

# Contoh input (ganti sesuai fitur dataset Titanic)
data = {
    "inputs": [[1, 0, 22, 7.25]]
}

response = requests.post(url, headers=headers, data=json.dumps(data))
print("Prediction result:", response.json())

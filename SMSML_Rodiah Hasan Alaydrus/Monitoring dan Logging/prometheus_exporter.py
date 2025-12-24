from flask import Flask, request, jsonify, Response
import requests
import time
import psutil
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

app = Flask(__name__)


# Metrics Khusus Model

REQUEST_COUNT = Counter(
    'mlflow_model_requests_total',
    'Total request ke MLflow Insurance Model'
)

CPU_USAGE = Gauge(
    'mlflow_model_cpu_usage_percent',
    'CPU usage server model'
)

RAM_USAGE = Gauge(
    'mlflow_model_ram_usage_percent',
    'RAM usage server model'
)

# Prometheus Metrics Endpoint
@app.route('/metrics', methods=['GET'])
def metrics():
    CPU_USAGE.set(psutil.cpu_percent(interval=1))
    RAM_USAGE.set(psutil.virtual_memory().percent)
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


# Proxy ke Model MLflow 
@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()

    REQUEST_COUNT.inc()

    # Endpoint Model 
    model_url = "http://localhost:5001/invocations"
    data = request.get_json()

    try:
        response = requests.post(model_url, json=data)
        latency = time.time() - start_time

        return jsonify(response.json())

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8001)
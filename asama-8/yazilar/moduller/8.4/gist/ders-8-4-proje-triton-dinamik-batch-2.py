# yolo11n/config.pbtxt: dinamik batch açık, D = 2 ms, 2 örnek
name: "yolo11n"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 2  kind: KIND_GPU  gpus: [ 0 ] } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }

# dinamik batch kapalı: dynamic_batching bloğunu sil; instance_group count: 1 ya da 2

# sunucu (8000, 1984, 8554, 8555 bu makinede yasak; yönlendirilmiş portlar 8100 ve üstü)
tritonserver --model-repository=/modeller --http-port=8100 --grpc-port=8101 --metrics-port=8102

# istemci: C başına bir çağrı, p95 için --percentile=95, CSV için -f
perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 --concurrency-range 32:32 --measurement-interval 5000 --percentile=95 -f tarama_32.csv

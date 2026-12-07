# model deposu: yolo11n/config.pbtxt + yolo11n/1/model.onnx   (ÇALIŞTIRILMADI)
name: "yolo11n"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
dynamic_batching {
  max_queue_delay_microseconds: 2000
}

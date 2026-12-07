name: "yolo_on"
backend: "python"
max_batch_size: 8
input [ { name: "HAM_JPEG"  data_type: TYPE_UINT8  dims: [ -1 ] } ]
output [
  { name: "GORUNTU_ON"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] },
  { name: "OLCEK_PAD"   data_type: TYPE_FP32  dims: [ 4 ] }
]
instance_group [ { count: 2  kind: KIND_CPU } ]

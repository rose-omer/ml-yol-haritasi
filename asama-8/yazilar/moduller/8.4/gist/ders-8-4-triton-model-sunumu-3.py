name: "yolo_son"
backend: "python"
max_batch_size: 8
input [
  { name: "CIKTI_HAM"  data_type: TYPE_FP32  dims: [ 84, 8400 ] },
  { name: "OLCEK_PAD"  data_type: TYPE_FP32  dims: [ 4 ] }
]
output [ { name: "TESPIT"  data_type: TYPE_FP32  dims: [ -1, 6 ] } ]
instance_group [ { count: 2  kind: KIND_CPU } ]

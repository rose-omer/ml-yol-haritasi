name: "yolo_hat"
platform: "ensemble"
max_batch_size: 8
input [ { name: "JPEG"  data_type: TYPE_UINT8  dims: [ -1 ] } ]
output [ { name: "TESPIT"  data_type: TYPE_FP32  dims: [ -1, 6 ] } ]
ensemble_scheduling {
  step [
    { model_name: "yolo_on"  model_version: -1
      input_map  { key: "HAM_JPEG"   value: "JPEG" }
      output_map { key: "GORUNTU_ON" value: "goruntu_tensor" }
      output_map { key: "OLCEK_PAD"  value: "olcek_pad" } },
    { model_name: "yolo11n"  model_version: -1
      input_map  { key: "goruntu"    value: "goruntu_tensor" }
      output_map { key: "cikti"      value: "cikti_ham" } },
    { model_name: "yolo_son"  model_version: -1
      input_map  { key: "CIKTI_HAM"  value: "cikti_ham" }
      input_map  { key: "OLCEK_PAD"  value: "olcek_pad" }
      output_map { key: "TESPIT"     value: "TESPIT" } }
  ]
}

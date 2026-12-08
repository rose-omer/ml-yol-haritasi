# 1) config_infer_yolo11n.txt (nvinfer)
[property]
gpu-id=0
net-scale-factor=0.0039215686274509803
model-color-format=0
onnx-file=yolo11n.onnx
model-engine-file=yolo11n.onnx_b4_gpu0_fp16.engine
labelfile-path=labels.txt
batch-size=4
network-mode=2
num-detected-classes=80
interval=0
gie-unique-id=1
process-mode=1
network-type=0
cluster-mode=2
maintain-aspect-ratio=1
symmetric-padding=0
parse-bbox-func-name=NvDsInferParseYolo11
custom-lib-path=./libnvdsinfer_yolo11.so

[class-attrs-all]
pre-cluster-threshold=0.25
nms-iou-threshold=0.7
topk=300

# 2) deepstream-app yapılandırması
[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[source0]
enable=1
type=4
uri=rtsp://KAMERA/akis
num-sources=1
latency=200

[streammux]
gpu-id=0
batch-size=1
batched-push-timeout=40000
width=1920
height=1080
live-source=1

[primary-gie]
enable=1
gie-unique-id=1
config-file=config_infer_yolo11n.txt

[tracker]
enable=0

[osd]
enable=1
border-width=2
text-size=14

[tiled-display]
enable=0

[sink0]
enable=1
type=1
sync=0

[message-converter]
enable=1
msg-conv-payload-type=1
msg-conv-config=msgconv_config.txt

[message-consumer0]
enable=0

# 3) gst-launch-1.0 (dört akış, mozaik)
gst-launch-1.0 nvstreammux name=mux batch-size=4 width=1920 height=1080 batched-push-timeout=40000 live-source=1 ! nvinfer config-file-path=config_infer_yolo11n.txt batch-size=4 interval=0 ! nvmultistreamtiler rows=2 columns=2 width=1280 height=720 ! nvvideoconvert ! nvdsosd ! nveglglessink sync=0 nvurisrcbin uri=rtsp://K1/akis ! mux.sink_0 nvurisrcbin uri=rtsp://K2/akis ! mux.sink_1 nvurisrcbin uri=rtsp://K3/akis ! mux.sink_2 nvurisrcbin uri=rtsp://K4/akis ! mux.sink_3

# 4) pyservicemaker (Python)
from pyservicemaker import Pipeline, Probe, BufferOperator
import sys

class KareSayaci(BufferOperator):
    def __init__(self):
        super().__init__()
        self.kare = 0
    def handle_buffer(self, buffer):
        self.kare += 1
        return True            # batch'i geçir (yalnız doğrulanmış çağrı kalıbı: handle_buffer)

hat = Pipeline("dort-akis")
for i, uri in enumerate(sys.argv[1:5]):
    hat.add("nvurisrcbin", f"src{i}", {"uri": uri})
hat.add("nvstreammux", "mux", {"batch-size": 4, "width": 1920, "height": 1080, "batched-push-timeout": 40000})
hat.add("nvinferbin", "infer", {"config-file-path": "config_infer_yolo11n.txt"})
hat.add("nvosdbin", "osd").add("fakesink", "sink", {"sync": 0})
for i in range(4):
    hat.link((f"src{i}", "mux"), ("", "sink_%u"))
hat.link("mux", "infer", "osd", "sink")
hat.attach("infer", Probe("sayac", KareSayaci()))
hat.start().wait()

# 5) özel çözümleyici (C++, derlenmedi)
extern "C" bool NvDsInferParseYolo11(
    std::vector<NvDsInferLayerInfo> const &layers, NvDsInferNetworkInfo const &net,
    NvDsInferParseDetectionParams const &params, std::vector<NvDsInferParseObjectInfo> &objs)
{
    const float *o = (const float *)layers[0].buffer;      // (84, 8400), kanal öncelikli
    const int N = 8400, NC = 80;
    for (int i = 0; i < N; ++i) {
        int cls = 0; float p = o[4 * N + i];
        for (int c = 1; c < NC; ++c) { float q = o[(4 + c) * N + i]; if (q > p) { p = q; cls = c; } }
        if (p < 0.25f) continue;
        float cx = o[i], cy = o[N + i], w = o[2 * N + i], h = o[3 * N + i];
        NvDsInferParseObjectInfo b;
        b.classId = cls; b.detectionConfidence = p;
        b.left = cx - w / 2; b.top = cy - h / 2; b.width = w; b.height = h;
        objs.push_back(b);
    }
    return true;
}
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYolo11);

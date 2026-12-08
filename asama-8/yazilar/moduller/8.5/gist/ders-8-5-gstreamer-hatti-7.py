import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
import numpy as np
Gst.init(None)
hat = Gst.parse_launch("rtspsrc location=... latency=200 ! ... ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink drop=true max-buffers=1 sync=false emit-signals=false")
sink = hat.get_by_name("sink")
sayac = {"gelen": 0, "son_pts": None, "bosluk": 0}
def prob(ped, bilgi):
    buf = bilgi.get_buffer()
    if sayac["son_pts"] is not None and buf.pts - sayac["son_pts"] > 1.5 * Gst.SECOND // 30:
        sayac["bosluk"] += round((buf.pts - sayac["son_pts"]) / (Gst.SECOND / 30)) - 1
    sayac["son_pts"] = buf.pts; sayac["gelen"] += 1
    return Gst.PadProbeReturn.OK
sink.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, prob)
hat.set_state(Gst.State.PLAYING)
while True:
    ornek = sink.emit("try-pull-sample", 1 * Gst.SECOND)
    if ornek is None: continue
    buf, caps = ornek.get_buffer(), ornek.get_caps().get_structure(0)
    ok, m = buf.map(Gst.MapFlags.READ)
    kare = np.frombuffer(m.data, np.uint8).reshape(caps.get_value("height"), caps.get_value("width"), 3).copy()
    buf.unmap(m)

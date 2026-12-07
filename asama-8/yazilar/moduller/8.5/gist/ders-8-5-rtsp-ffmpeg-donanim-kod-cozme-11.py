# mediamtx.yml (8554 bu makinede yasak; 8100 üstü kullan)
rtspAddress: :8100
rtspTransports: [tcp, udp]
paths:
  all_others:

# test akışını yayınla (video döngüde)
ffmpeg -re -stream_loop -1 -i test.mp4 -c copy -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8100/kamera1

# akışı incele: kodek, GOP, kare türü ve zaman damgası
ffprobe -rtsp_transport tcp -select_streams v -show_entries stream=codec_name,avg_frame_rate,width,height rtsp://127.0.0.1:8100/kamera1
ffprobe -rtsp_transport tcp -select_streams v -show_entries packet=pts,dts,size,flags -read_intervals %+5 -of csv rtsp://127.0.0.1:8100/kamera1

# NVDEC ile oku, kare GPU'da kalsın
ffmpeg -rtsp_transport tcp -fflags nobuffer -hwaccel cuda -hwaccel_output_format cuda -i rtsp://127.0.0.1:8100/kamera1 -f null -

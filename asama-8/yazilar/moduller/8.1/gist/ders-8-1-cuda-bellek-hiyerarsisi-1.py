# 1) Üç bölüm: Speed Of Light, bellek tabloları, doluluk (bu makinede çalıştırılmadı)
ncu --kernel-name transpoz_saf --launch-count 1 ^
    --section SpeedOfLight --section MemoryWorkloadAnalysis_Tables --section Occupancy ^
    -o transpoz_saf asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0003_bellek_hiyerarsisi.py

# 2) Sektör ve istek sayaçları (bu makinede çalıştırılmadı; metrik adlarını
#    kendi sürümünde "ncu --query-metrics" ile denetle)
ncu -k transpoz_saf -c 1 --metrics ^
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,^
l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,l1tex__t_requests_pipe_lsu_mem_global_op_st.sum,^
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum ^
    -o transpoz_sektor asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0003_bellek_hiyerarsisi.py

# 3) Rapor dosyasını aç, ham metrikleri CSV olarak yaz (bu makinede çalıştırılmadı)
ncu --import transpoz_sektor.ncu-rep --page raw --csv --print-units base > transpoz_sektor.csv

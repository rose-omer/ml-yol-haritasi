colmap feature_extractor --database_path db.db --image_path goruntu \
    --ImageReader.camera_model PINHOLE --ImageReader.single_camera 1 \
    --ImageReader.camera_params "517.3,516.5,318.6,255.3"
colmap sequential_matcher --database_path db.db --SequentialMatching.overlap 10
# ya da: colmap exhaustive_matcher --database_path db.db
mkdir sparse
colmap mapper --database_path db.db --image_path goruntu --output_path sparse
colmap model_converter --input_path sparse/0 --output_path sparse_txt --output_type TXT
colmap global_mapper --database_path db.db --image_path goruntu --output_path sparse_kuresel

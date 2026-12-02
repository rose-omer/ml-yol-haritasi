# 1. Bağımlılıklar (Ubuntu)
sudo apt update
sudo apt install -y build-essential cmake git pkg-config \
     libeigen3-dev libopencv-dev libglew-dev libgl1-mesa-dev \
     libboost-serialization-dev libssl-dev python3-dev

# 2. Pangolin (görselleştirme)
git clone https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin && cmake -B build && cmake --build build -j4 && sudo cmake --install build && cd ..

# 3. ORB-SLAM3 (DBoW2 ve g2o depo içinde; build.sh sözlüğü de açar: Vocabulary/ORBvoc.txt)
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
cd ORB_SLAM3 && chmod +x build.sh && ./build.sh

# 4. TUM fr1_xyz verisi
mkdir -p ~/veri && cd ~/veri
wget https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz
tar xzf rgbd_dataset_freiburg1_xyz.tgz
cd ~/ORB_SLAM3

# 5a. Tek kamera: KeyFrameTrajectory.txt yazar (yalnız ana kareler)
./Examples/Monocular/mono_tum Vocabulary/ORBvoc.txt Examples/Monocular/TUM1.yaml \
    ~/veri/rgbd_dataset_freiburg1_xyz

# 5b. RGB-D: CameraTrajectory.txt (her kare) ve KeyFrameTrajectory.txt yazar
#     ilişkilendirme dosyası yoksa TUM'un associate.py betiğiyle üret:
#     python associate.py rgb.txt depth.txt > fr1_xyz.txt
./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt Examples/RGB-D/TUM1.yaml \
    ~/veri/rgbd_dataset_freiburg1_xyz Examples/RGB-D/associations/fr1_xyz.txt

# 5c. EuRoC (ör. MH01, tek kamera + IMU)
./Examples/Monocular-Inertial/mono_inertial_euroc Vocabulary/ORBvoc.txt \
    Examples/Monocular-Inertial/EuRoC.yaml ~/veri/EuRoC/MH01 \
    Examples/Monocular-Inertial/EuRoC_TimeStamps/MH01.txt dataset-MH01_monoi

# 6. Değerlendirme: bu dersin betiği (TUM biçimi: zaman tx ty tz qx qy qz qw)
python 0024_slam_degerlendirme.py KeyFrameTrajectory.txt mono
python 0024_slam_degerlendirme.py CameraTrajectory.txt rgbd

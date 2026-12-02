# 1) bağımlılıklar ve derleme (bu makinede çalıştırılmadı)
sudo apt install build-essential cmake git libeigen3-dev libopencv-dev libglew-dev libboost-all-dev libssl-dev
git clone https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin && mkdir build && cd build && cmake .. && make -j8 && sudo make install && cd ../..
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
cd ORB_SLAM3 && chmod +x build.sh && ./build.sh      # Vocabulary/ORBvoc.txt de açılır

# 2) aynı 197 kare: kodun yazdığı rgb.txt ile ayrı bir sıra klasörü
mkdir -p ~/tum0025
ln -s ~/veri/rgbd_dataset_freiburg1_xyz/rgb ~/tum0025/rgb
cp asama-4/.denetim/0025_ara/orbslam3/rgb.txt ~/tum0025/rgb.txt

# 3) tek kamera (monocular), TUM fr1 kalibrasyonu (TUM1.yaml) ile
./Examples/Monocular/mono_tum Vocabulary/ORBvoc.txt Examples/Monocular/TUM1.yaml ~/tum0025

# 4) çıktı: KeyFrameTrajectory.txt (TUM biçimi: t tx ty tz qx qy qz qw)
cp KeyFrameTrajectory.txt asama-4/.denetim/0025_ara/orbslam3/
# sonra bu dersin betiğini yeniden çalıştır: ORB-SLAM3 satırları tabloya eklenir

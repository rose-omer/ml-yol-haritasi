# Yükleme (bu makinede çalıştırılmadı: hesap ve ağ gerekir)
# Önce terminalde: hf auth login
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
api.create_repo(repo_id="sen/digits-lojistik", exist_ok=True)
api.upload_folder(folder_path="hub_ornegi", repo_id="sen/digits-lojistik")

# Kullanıcı tarafı: dosya indirilir ve önbelleğe alınır
yol = hf_hub_download(repo_id="sen/digits-lojistik", filename="model.npz")

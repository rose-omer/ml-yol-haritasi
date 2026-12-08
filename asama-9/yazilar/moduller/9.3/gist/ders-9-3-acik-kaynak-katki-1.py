# 1. GitHub'da "Fork" düğmesi: github.com/sen/kucukolcut oluşur
# 2. Çatalı yerele kopyala; origin = çatalın
git clone https://github.com/sen/kucukolcut.git
cd kucukolcut
git remote add upstream https://github.com/proje/kucukolcut.git
git remote -v                       # origin ve upstream görünür

# 3-4. Yukarı akışla eşitle (GitHub Docs, "Syncing a fork")
git fetch upstream
git checkout main
git merge upstream/main
git push origin main                # çatalın main'i de güncellenir

# Konu dalı: main'de çalışma
git checkout -b ayar-butcesi-egrisi
# ... kod, test, commit ...

# 5. İlk itme
git push -u origin ayar-butcesi-egrisi

# Sonra: istek açıkken main ilerlerse
git fetch upstream
git checkout main
git merge upstream/main
git push origin main
git checkout ayar-butcesi-egrisi
git rebase main                     # dalı güncel main'in üstüne taşı
git push --force-with-lease origin ayar-butcesi-egrisi   # rebase geçmişi değiştirdi

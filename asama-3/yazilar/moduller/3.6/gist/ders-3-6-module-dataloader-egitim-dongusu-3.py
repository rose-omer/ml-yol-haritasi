import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


class DegiskenUzunluk(Dataset):
    """i. örnek: değeri (i+1) olan, uzunluğu farklı bir dizi ve bir etiket."""
    def __init__(self):
        self.uzunluklar = [3, 5, 2, 4]

    def __len__(self):
        return len(self.uzunluklar)

    def __getitem__(self, i):
        return torch.full((self.uzunluklar[i],), float(i + 1)), torch.tensor(i % 2)


def pad_collate(batch):                       # batch: [(dizi, etiket), ...] listesi
    xs, ys = zip(*batch)                      # dizileri ve etiketleri ayır
    uzunluk = torch.tensor([len(x) for x in xs])                      # gerçek uzunluklar (maske için lazım)
    X = pad_sequence(xs, batch_first=True, padding_value=0.0)         # en uzun diziye göre sıfırla doldur
    return X, uzunluk, torch.stack(ys)


if __name__ == "__main__":                    # Windows'ta işçi kullanırsan bu koruma şart
    yukleyici = DataLoader(DegiskenUzunluk(), batch_size=4, shuffle=False, collate_fn=pad_collate)
    X, uzunluk, y = next(iter(yukleyici))
    print(tuple(X.shape), uzunluk.tolist(), y.tolist())
    print(X.tolist())
    try:
        next(iter(DataLoader(DegiskenUzunluk(), batch_size=4)))       # varsayılan collate_fn: torch.stack dener
    except RuntimeError:
        print("varsayılan collate_fn: uzunluklar farklı, yığılamadı")

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

MODEL_DIR = Path(__file__).resolve().parent / "models"

CLASS_NAMES = ["COVID-19", "Lung Opacity", "Normal", "Viral Pneumonia"]

VIT_CONFIGS = {
    "ViT-Tiny": {"embed_dim": 192, "depth": 12, "num_heads": 3, "mlp_ratio": 4},
    "ViT-Small": {"embed_dim": 384, "depth": 12, "num_heads": 6, "mlp_ratio": 4},
    "ViT-Base": {"embed_dim": 768, "depth": 12, "num_heads": 12, "mlp_ratio": 4},
}

# Bobot hasil pelatihan lanjutan (notebook vit-lanjut-training-earlystop, folder checkpoints_lanjut).
# Model dipilih menurut Macro F1 validasi; angka uji hanya untuk keterangan di antarmuka.
MODELS = {
    "ViT-Tiny ViT-FAN (cosine ratio 7%)": {
        "file": "S1_ViT-FAN_ViT-Tiny_r7_lanjut.pth",
        "variant": "ViT-Tiny",
        "ffn": "fan",
        "cosine_ratio": 0.07,
        "role": "ViT-FAN terbaik",
        "description": "ViT-Tiny dengan lapisan pertama blok MLP diganti FAN (cosine ratio 7%), dilatih pada data "
                       "latih seimbang (S1). Macro F1 validasi tertinggi di antara model ViT-FAN.",
        "test_macro_f1": 87.77,
        "test_accuracy": 87.48,
    },
    "ViT-Tiny ViT-MLP": {
        "file": "S1_ViT-MLP_ViT-Tiny_r0_lanjut.pth",
        "variant": "ViT-Tiny",
        "ffn": "mlp",
        "cosine_ratio": 0.0,
        "role": "pembanding ViT-FAN",
        "description": "ViT-Tiny standar dengan blok MLP (GELU), dilatih pada data latih seimbang (S1). Pembanding "
                       "langsung untuk ViT-FAN pada varian dan skenario yang sama.",
        "test_macro_f1": 87.74,
        "test_accuracy": 87.39,
    },
    "ViT-Small ViT-MLP": {
        "file": "S1_ViT-MLP_ViT-Small_r0_lanjut.pth",
        "variant": "ViT-Small",
        "ffn": "mlp",
        "cosine_ratio": 0.0,
        "role": "terbaik keseluruhan",
        "description": "ViT-Small standar dengan blok MLP (GELU), dilatih pada data latih seimbang (S1). Macro F1 "
                       "validasi tertinggi di antara seluruh model hasil pelatihan lanjutan.",
        "test_macro_f1": 88.51,
        "test_accuracy": 87.95,
    },
}

IMG_SIZE = 224

PREPROCESS = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = self.attn_drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1))
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(B, N, D)))


class MLP(nn.Module):
    def __init__(self, embed_dim, mlp_ratio=4, dropout=0.1):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(self.act(self.fc1(x)))
        return self.dropout(self.fc2(x))


class FAN(nn.Module):
    def __init__(self, embed_dim, mlp_ratio=4, cosine_ratio=0.5, dropout=0.1):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.d_p = int(hidden_dim * float(cosine_ratio)) // 2
        self.d_m = hidden_dim - 2 * self.d_p
        self.linear_p = nn.Linear(embed_dim, self.d_p) if self.d_p > 0 else None
        if self.d_m > 0:
            self.linear_m = nn.Linear(embed_dim, self.d_m)
            self.act_m = nn.GELU()
        else:
            self.linear_m = None
            self.act_m = None
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(2 * self.d_p + self.d_m, embed_dim)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x):
        feats = []
        if self.linear_p is not None:
            z_p = self.linear_p(x)
            feats.append(torch.cos(z_p))
            feats.append(torch.sin(z_p))
        if self.linear_m is not None:
            feats.append(self.act_m(self.linear_m(x)))
        out = self.dropout(torch.cat(feats, dim=-1))
        return self.out_dropout(self.fc_out(out))


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, dropout=0.1, ffn="mlp", cosine_ratio=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self._ffn = ffn
        if ffn == "fan":
            self.fan = FAN(embed_dim, mlp_ratio=mlp_ratio, cosine_ratio=cosine_ratio, dropout=dropout)
        else:
            self.mlp = MLP(embed_dim, mlp_ratio, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        ffn = self.fan if self._ffn == "fan" else self.mlp
        return x + ffn(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=4, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4, dropout=0.1, ffn="mlp", cosine_ratio=0.0):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, ffn, cosine_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0])


def build_model(name):
    spec = MODELS[name]
    cfg = VIT_CONFIGS[spec["variant"]]
    return ViT(img_size=IMG_SIZE, num_classes=len(CLASS_NAMES), embed_dim=cfg["embed_dim"], depth=cfg["depth"],
               num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"], ffn=spec["ffn"],
               cosine_ratio=spec["cosine_ratio"])


def checkpoint_path(name):
    return MODEL_DIR / MODELS[name]["file"]


def load_model(name, device="cpu"):
    path = checkpoint_path(name)
    if not path.is_file():
        raise FileNotFoundError(path)
    model = build_model(name)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.to(device).eval()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def to_rgb(img):
    if img.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8))
    return img.convert("RGB")


@torch.inference_mode()
def predict(model, img, device="cpu"):
    x = PREPROCESS(to_rgb(img)).unsqueeze(0).to(device)
    return torch.softmax(model(x), dim=1)[0].cpu().numpy()


@torch.inference_mode()
def predict_batch(model, imgs, device="cpu", batch_size=16):
    """Klasifikasi banyak citra sekaligus.

    Citra diproses per batch (bukan satu per satu), sehingga satu kali forward pass menghitung
    beberapa citra. Pra-pemrosesan sama persis dengan predict(), dan model dalam mode eval tidak
    punya lapisan yang bergantung pada isi batch (LayerNorm dihitung per token), jadi hasilnya
    sama dengan klasifikasi satu per satu.
    """
    out = []
    for i in range(0, len(imgs), batch_size):
        x = torch.stack([PREPROCESS(to_rgb(img)) for img in imgs[i:i + batch_size]]).to(device)
        out.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
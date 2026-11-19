"""torch_side/models.py — model PyTorch dengan nama modul yang sepadan Keras.

Nama modul sengaja mencerminkan nama lapisan Keras: "block2.conv1" pada PyTorch
adalah "block2_conv1" pada Keras. Pemuat bobot memasangkan berdasarkan nama,
bukan menebak dari bentuk — lihat alasannya di patch-resnet8-keras.md.

Bobot awal SELALU datang dari common/weights.py. Kalau pemuatan gagal atau
bentuknya tidak cocok, proses berhenti dengan kode keluar bukan nol.
"""

from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.arch import CUSTOM_VARIANTS, describe
from common.weights import (keras_dense_to_torch, load_file, load_trained,
                            torch_dense_to_keras)

BN_KONDISI = {
    # (eps, momentum PyTorch). Konvensi momentum PyTorch berlawanan dengan Keras:
    # 0,1 di sini setara 0,9 di Keras.
    "matched": (1e-5, 0.1),
    # Pada kondisi ablasi sisi PyTorch tidak berubah; yang memakai nilai bawaan
    # berbeda hanyalah Keras (eps 1e-3, momentum 0,99 == 0,01 PyTorch).
    "keras_default": (1e-5, 0.1),
}


class LeNet5(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)
        self.pool = nn.AvgPool2d(2, 2)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))
        x = torch.tanh(self.conv3(x))
        x = torch.flatten(x, 1)
        x = torch.tanh(self.fc1(x))
        return self.fc2(x)


class CustomCNN(nn.Module):
    def __init__(self, variant: Dict[str, Any], input_size: int, dropout: bool = True) -> None:
        super().__init__()
        f1, f2 = variant["filters"]
        self.pool2_enabled = bool(variant["pool2"])
        self.conv3_enabled = bool(variant["conv3"])
        self.conv1 = nn.Conv2d(1, f1, 3)
        self.conv2 = nn.Conv2d(f1, f2, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(f2, 128, 3) if self.conv3_enabled else None
        self.dropout = nn.Dropout(p=variant["dropout"] if dropout else 0.0)
        flat = self._flat_dim(input_size)
        self.fc1 = nn.Linear(flat, variant["dense"])
        self.fc2 = nn.Linear(variant["dense"], 10)

    def _flat_dim(self, input_size: int) -> int:
        h = (input_size - 2) // 2                       # conv1 3x3 lalu pool
        h = h - 2                                        # conv2 3x3
        if self.pool2_enabled:
            h = h // 2
        c = self.conv2.out_channels
        if self.conv3_enabled:
            h, c = h - 2, 128
        return h * h * c

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = F.relu(self.conv2(x))
        if self.pool2_enabled:
            x = self.pool(x)
        if self.conv3 is not None:
            x = F.relu(self.conv3(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(self._features(x), 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class ResNetBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, eps: float, mom: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out, eps=eps, momentum=mom)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out, eps=eps, momentum=mom)
        self.proj = None
        if stride != 1 or c_in != c_out:
            self.proj = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out, eps=eps, momentum=mom),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.proj is None else self.proj(x)
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(y + identity)


class ResNet8(nn.Module):
    def __init__(self, eps: float = 1e-5, mom: float = 0.1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 16, 3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(16, eps=eps, momentum=mom)
        self.block1 = ResNetBlock(16, 16, 1, eps, mom)
        self.block2 = ResNetBlock(16, 32, 2, eps, mom)
        self.block3 = ResNetBlock(32, 64, 2, eps, mom)
        self.fc = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)))
        x = self.block3(self.block2(self.block1(x)))
        x = x.mean(dim=(2, 3))          # GAP, setara GlobalAveragePooling2D Keras
        return self.fc(x)


def build_model(arch: str, variant: str = "V0", input_size: int = 32,
                bn: str = "matched", dropout: bool = True) -> nn.Module:
    if arch == "lenet5":
        return LeNet5()
    if arch == "custom":
        if variant not in CUSTOM_VARIANTS:
            raise ValueError(f"Varian custom tidak dikenal: {variant}")
        return CustomCNN(CUSTOM_VARIANTS[variant], input_size, dropout=dropout)
    if arch == "resnet8":
        eps, mom = BN_KONDISI[bn]
        return ResNet8(eps=eps, mom=mom)
    raise ValueError(f"Arsitektur tidak dikenal: {arch}")


# --------------------------------------------------------------------------
# Pemuat bobot kanonik
# --------------------------------------------------------------------------
def _modul_bernama(model: nn.Module) -> Dict[str, nn.Module]:
    return {n.replace(".", "_"): m for n, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d))}


def _suntik(model: nn.Module, spec: Dict[str, Any], bobot: Dict[str, np.ndarray]) -> int:
    """Pasang bobot tata letak Keras ke modul PyTorch berdasarkan NAMA."""
    modul = _modul_bernama(model)
    nama_spec = [L["name"] for L in spec["layers"]]
    if sorted(modul) != sorted(nama_spec):
        raise SystemExit(
            "GALAT: nama modul PyTorch tidak cocok dengan deskripsi arsitektur.\n"
            f"  modul  : {sorted(modul)}\n  spesifikasi: {sorted(nama_spec)}")

    with torch.no_grad():
        for L in spec["layers"]:
            nama, m = L["name"], modul[L["name"]]
            if L["kind"] == "conv":
                w = np.ascontiguousarray(bobot[f"{nama}/0"].transpose(3, 2, 0, 1))
                _tetapkan(m.weight, w, nama, "weight")
                if L["bias"]:
                    _tetapkan(m.bias, bobot[f"{nama}/1"], nama, "bias")
            elif L["kind"] == "dense":
                w = keras_dense_to_torch(bobot[f"{nama}/0"], L.get("flatten_from"))
                _tetapkan(m.weight, w, nama, "weight")
                if L["bias"]:
                    _tetapkan(m.bias, bobot[f"{nama}/1"], nama, "bias")
            else:
                _tetapkan(m.weight, bobot[f"{nama}/0"], nama, "gamma")
                _tetapkan(m.bias, bobot[f"{nama}/1"], nama, "beta")
                _tetapkan(m.running_mean, bobot[f"{nama}/2"], nama, "running_mean")
                _tetapkan(m.running_var, bobot[f"{nama}/3"], nama, "running_var")
                m.num_batches_tracked.zero_()

    n_par = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if n_par != spec["trainable_params"]:
        raise SystemExit(f"GALAT: parameter terlatih {n_par:,} != "
                         f"{spec['trainable_params']:,} menurut deskripsi.")
    return n_par


def load_canonical(model: nn.Module, arch: str, variant: str, seed: int,
                   input_size: int = 32, init_dir: str = None) -> Dict[str, Any]:
    """Suntikkan bobot awal kanonik. Kegagalan apa pun berarti SystemExit."""
    kwargs = {} if init_dir is None else {"init_dir": init_dir}
    bobot, meta = load_file(arch, variant, seed, input_size, **kwargs)
    n_par = _suntik(model, describe(arch, variant, input_size), bobot)
    return {"dimuat": True, "berkas": meta.get("checksum"),
            "init_checksum": meta["checksum"], "trainable_params": n_par,
            "sumber": "common/weights.py"}


def load_npz(model: nn.Module, arch: str, variant: str, path: str,
             input_size: int = 32) -> Dict[str, Any]:
    """Muat bobot TERLATIH dari jalur sembarang (hasil --save-model).

    Bobotnya boleh berasal dari lengan PyTorch maupun TensorFlow: keduanya
    menulis tata letak Keras yang sama, dan pemasangannya memakai jalur yang
    sama dengan bobot awal kanonik.
    """
    bobot, meta = load_trained(path, arch, variant, input_size)
    n_par = _suntik(model, describe(arch, variant, input_size), bobot)
    return {"dimuat": True, "checksum": meta["checksum"], "trainable_params": n_par,
            "meta": meta}


def ekspor_bobot(model: nn.Module, arch: str, variant: str,
                 input_size: int = 32) -> Dict[str, np.ndarray]:
    """Bobot model PyTorch dalam tata letak Keras, berkunci nama lapisan."""
    spec = describe(arch, variant, input_size)
    modul = _modul_bernama(model)
    keluar: Dict[str, np.ndarray] = {}
    for L in spec["layers"]:
        nama, m = L["name"], modul[L["name"]]
        ambil = lambda t: t.detach().cpu().numpy().astype(np.float32)
        if L["kind"] == "conv":
            keluar[f"{nama}/0"] = np.ascontiguousarray(ambil(m.weight).transpose(2, 3, 1, 0))
            if L["bias"]:
                keluar[f"{nama}/1"] = ambil(m.bias)
        elif L["kind"] == "dense":
            keluar[f"{nama}/0"] = torch_dense_to_keras(ambil(m.weight), L.get("flatten_from"))
            if L["bias"]:
                keluar[f"{nama}/1"] = ambil(m.bias)
        else:
            keluar[f"{nama}/0"] = ambil(m.weight)
            keluar[f"{nama}/1"] = ambil(m.bias)
            keluar[f"{nama}/2"] = ambil(m.running_mean)
            keluar[f"{nama}/3"] = ambil(m.running_var)
    return keluar


def _tetapkan(param: torch.Tensor, nilai: np.ndarray, nama: str, apa: str) -> None:
    if tuple(param.shape) != tuple(nilai.shape):
        raise SystemExit(f"GALAT: bentuk {apa} '{nama}' pada model {tuple(param.shape)} "
                         f"!= bobot kanonik {tuple(nilai.shape)}.")
    param.copy_(torch.from_numpy(np.ascontiguousarray(nilai, dtype=np.float32)))


if __name__ == "__main__":
    for arch, v in (("lenet5", "base"), ("custom", "V0"), ("resnet8", "base")):
        m = build_model(arch, v)
        info = load_canonical(m, arch, v, 0)
        print(f"{arch:<8} {info['trainable_params']:>9,} par  "
              f"init {info['init_checksum']}  modul {len(_modul_bernama(m))}")

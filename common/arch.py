"""common/arch.py — sumber tunggal deskripsi arsitektur.

HANYA numpy + stdlib. Dipakai oleh:
  - common/weights.py   : bentuk bobot awal kanonik
  - torch_side/models.py: pembangun modul PyTorch
  - tf_side/models.py   : pembangun lapisan Keras
  - analyze.py          : tabel topologi (parameter, lapisan, FLOPs)

Semua bentuk bobot dinyatakan dalam TATA LETAK KERAS:
  conv  : (kh, kw, c_in, c_out)          bias (c_out,)
  dense : (in_features, out_features)    bias (out,)
  bn    : gamma, beta, moving_mean, moving_var  masing-masing (c,)

Nama lapisan memakai garis bawah ("block2_conv1"). Sisi PyTorch memakai titik
("block2.conv1"); konversinya cukup name.replace(".", "_").
"""

from typing import Any, Dict, List, Tuple

CUSTOM_VARIANTS: Dict[str, Dict[str, Any]] = {
    "V0": {"filters": (32, 64), "dropout": 0.5, "dense": 128, "pool2": True, "conv3": False},
    "V1": {"filters": (16, 32), "dropout": 0.5, "dense": 128, "pool2": True, "conv3": False},
    "V2": {"filters": (64, 128), "dropout": 0.5, "dense": 128, "pool2": True, "conv3": False},
    "V3": {"filters": (32, 64), "dropout": 0.0, "dense": 128, "pool2": True, "conv3": False},
    "V4": {"filters": (32, 64), "dropout": 0.25, "dense": 128, "pool2": True, "conv3": False},
    "V5": {"filters": (32, 64), "dropout": 0.5, "dense": 64, "pool2": True, "conv3": False},
    "V6": {"filters": (32, 64), "dropout": 0.5, "dense": 128, "pool2": False, "conv3": False},
    "V7": {"filters": (32, 64), "dropout": 0.5, "dense": 128, "pool2": True, "conv3": True},
}

ARCHITECTURES = ("lenet5", "custom", "resnet8")

# Skema inisialisasi kanonik. Nilainya dibangkitkan NumPy sekali lalu dipakai
# ketiga lengan, jadi perbedaan bawaan kedua framework tidak lagi berperan.
#   he_fan_out  : normal, std = sqrt(2 / (kh*kw*c_out))   -> konvolusi ber-ReLU
#   he_fan_in   : normal, std = sqrt(2 / fan_in)          -> dense ber-ReLU
#   pt_default  : uniform +-1/sqrt(fan_in) untuk bobot dan bias
#                 (kaiming_uniform a=sqrt(5), bawaan torch.nn)
INIT_HE_FAN_OUT = "he_fan_out"
INIT_HE_FAN_IN = "he_fan_in"
INIT_PT_DEFAULT = "pt_default"


class _Walk:
    """Penelusur arsitektur: mencatat lapisan berbobot, bentuk, dan FLOPs."""

    def __init__(self, input_size: int) -> None:
        self.h = input_size
        self.w = input_size
        self.c = 1
        self.layers: List[Dict[str, Any]] = []
        self.macs = 0          # multiply-accumulate per citra
        self.act_ops = 0       # operasi elemen (ReLU/tanh/add/pool) per citra
        self.flat_shape = None  # (H, W, C) tepat sebelum flatten

    # -- lapisan berbobot ---------------------------------------------------
    def conv(self, name, c_out, k, stride=1, pad=0, bias=True, init=INIT_HE_FAN_OUT):
        h = (self.h + 2 * pad - k) // stride + 1
        w = (self.w + 2 * pad - k) // stride + 1
        self.layers.append({
            "name": name, "kind": "conv", "init": init, "bias": bias,
            "shape": (k, k, self.c, c_out), "bias_shape": (c_out,),
            "fan_in": k * k * self.c, "fan_out": k * k * c_out,
            "out_hw": (h, w), "stride": stride, "pad": pad,
        })
        self.macs += h * w * c_out * k * k * self.c
        self.h, self.w, self.c = h, w, c_out

    def bn(self, name, eps_key="bn"):
        self.layers.append({
            "name": name, "kind": "bn", "init": "bn",
            "shape": (self.c,), "bias_shape": (self.c,),
            "fan_in": self.c, "fan_out": self.c, "out_hw": (self.h, self.w),
        })
        self.act_ops += 2 * self.h * self.w * self.c

    def dense(self, name, out, bias=True, init=INIT_HE_FAN_IN, flatten_from=None):
        in_f = self.c if flatten_from is None else int(
            flatten_from[0] * flatten_from[1] * flatten_from[2])
        self.layers.append({
            "name": name, "kind": "dense", "init": init, "bias": bias,
            "shape": (in_f, out), "bias_shape": (out,),
            "fan_in": in_f, "fan_out": out,
            "flatten_from": tuple(int(v) for v in flatten_from) if flatten_from else None,
        })
        self.macs += in_f * out
        self.c = out

    # -- lapisan tanpa bobot ------------------------------------------------
    def pool(self, k=2, stride=2):
        self.h = (self.h - k) // stride + 1
        self.w = (self.w - k) // stride + 1
        self.act_ops += self.h * self.w * self.c * k * k

    def gap(self):
        self.act_ops += self.h * self.w * self.c
        self.flat_shape = (1, 1, self.c)
        self.h = self.w = 1

    def flatten(self):
        self.flat_shape = (self.h, self.w, self.c)
        return self.flat_shape

    def act(self):
        self.act_ops += self.h * self.w * self.c

    def add(self):
        self.act_ops += self.h * self.w * self.c


def _lenet5(input_size: int) -> _Walk:
    g = _Walk(input_size)
    g.conv("conv1", 6, 5, init=INIT_PT_DEFAULT); g.act(); g.pool()
    g.conv("conv2", 16, 5, init=INIT_PT_DEFAULT); g.act(); g.pool()
    g.conv("conv3", 120, 5, init=INIT_PT_DEFAULT); g.act()
    fs = g.flatten()
    g.dense("fc1", 84, init=INIT_PT_DEFAULT, flatten_from=fs); g.act()
    g.dense("fc2", 10, init=INIT_PT_DEFAULT)
    return g


def _custom(input_size: int, variant: str) -> _Walk:
    v = CUSTOM_VARIANTS[variant]
    f1, f2 = v["filters"]
    g = _Walk(input_size)
    g.conv("conv1", f1, 3); g.act(); g.pool()
    g.conv("conv2", f2, 3); g.act()
    if v["pool2"]:
        g.pool()
    if v["conv3"]:
        g.conv("conv3", 128, 3); g.act()
    fs = g.flatten()
    g.dense("fc1", v["dense"], flatten_from=fs); g.act()
    g.dense("fc2", 10, init=INIT_PT_DEFAULT)
    return g


def _resnet_block(g: _Walk, tag: str, c_out: int, stride: int, projection: bool) -> None:
    h_in, w_in, c_in = g.h, g.w, g.c
    g.conv(f"{tag}_conv1", c_out, 3, stride=stride, pad=1, bias=False)
    g.bn(f"{tag}_bn1"); g.act()
    g.conv(f"{tag}_conv2", c_out, 3, stride=1, pad=1, bias=False)
    g.bn(f"{tag}_bn2")
    if projection:
        h_out, w_out, c_out_main = g.h, g.w, g.c
        g.h, g.w, g.c = h_in, w_in, c_in
        g.conv(f"{tag}_proj_0", c_out, 1, stride=stride, pad=0, bias=False)
        g.bn(f"{tag}_proj_1")
        g.h, g.w, g.c = h_out, w_out, c_out_main
    g.add(); g.act()


def _resnet8(input_size: int) -> _Walk:
    g = _Walk(input_size)
    g.conv("conv", 16, 3, stride=1, pad=1, bias=False)
    g.bn("bn"); g.act()
    _resnet_block(g, "block1", 16, stride=1, projection=False)
    _resnet_block(g, "block2", 32, stride=2, projection=True)
    _resnet_block(g, "block3", 64, stride=2, projection=True)
    g.gap()
    g.dense("fc", 10, init=INIT_PT_DEFAULT)
    return g


def describe(arch: str, variant: str = "V0", input_size: int = 32) -> Dict[str, Any]:
    """Kembalikan deskripsi lengkap: lapisan berbobot, parameter, dan FLOPs."""
    if arch == "lenet5":
        g = _lenet5(input_size)
    elif arch == "custom":
        g = _custom(input_size, variant)
    elif arch == "resnet8":
        g = _resnet8(input_size)
    else:
        raise ValueError(f"Arsitektur tidak dikenal: {arch}")

    params = 0
    for L in g.layers:
        if L["kind"] == "bn":
            params += 2 * L["shape"][0]           # gamma dan beta terlatih
        else:
            params += int(_prod(L["shape"]))
            if L["bias"]:
                params += int(L["bias_shape"][0])
    return {
        "arch": arch,
        "variant": variant if arch == "custom" else "base",
        "input_size": input_size,
        "layers": g.layers,
        "trainable_params": params,
        "weighted_layers": sum(1 for L in g.layers if L["kind"] in ("conv", "dense")),
        "param_modules": len(g.layers),
        "macs_per_image": int(g.macs),
        "flops_per_image": int(2 * g.macs),        # 1 MAC = 2 FLOPs
        "elementwise_ops_per_image": int(g.act_ops),
    }


def layer_specs(arch: str, variant: str = "V0", input_size: int = 32) -> List[Dict[str, Any]]:
    return describe(arch, variant, input_size)["layers"]


def _prod(t: Tuple[int, ...]) -> int:
    out = 1
    for v in t:
        out *= int(v)
    return out


if __name__ == "__main__":
    for a, v in (("lenet5", "base"), ("custom", "V0"), ("resnet8", "base")):
        d = describe(a, v)
        print(f"{a:<8} {d['trainable_params']:>10,} par  "
              f"{d['weighted_layers']:>2} lapisan berbobot  "
              f"{d['param_modules']:>2} modul berparameter  "
              f"{d['flops_per_image']:>12,} FLOPs/citra")

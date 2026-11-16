"""comfy_nodes(ComfyUI 커스텀 노드)를 ComfyUI 없이 확인한다. comfy 모듈은 가짜로 채운다. 실행: .venv/bin/python test_comfy_nodes.py"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import torch

# ── 가짜 comfy ──
comfy = types.ModuleType("comfy")
for name in ("latent_formats", "model_management", "utils", "sd"):
    setattr(comfy, name, types.ModuleType(f"comfy.{name}"))
    sys.modules[f"comfy.{name}"] = getattr(comfy, name)
sys.modules["comfy"] = comfy


class Wan22:
    def process_out(self, latent):
        return latent * 2 + 100  # 알아보기 쉬운 값: 생성할 자리는 이 값이 된다


comfy.latent_formats.Wan22 = Wan22
comfy.model_management.intermediate_device = lambda: torch.device("cpu")
comfy.utils.common_upscale = lambda x, w, h, method, crop: torch.nn.functional.interpolate(x, size=(h, w))
nodes = types.ModuleType("nodes")
folder_paths = types.ModuleType("folder_paths")
folder_paths.get_filename_list = lambda kind: ["anim.gguf"] if kind == "unet_gguf" else []
sys.modules["nodes"], sys.modules["folder_paths"] = nodes, folder_paths

spec = importlib.util.spec_from_file_location("kidsyt_nodes", Path(__file__).parent / "comfy_nodes/__init__.py")
kn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kn)


class FakeVAE:
    """Wan 2.2 VAE 모양만: [N, H, W, 3] → [1, 48, (N-1)//4+1, H/16, W/16]. 값은 그 자리 그림의 빨강 평균(나중에 어디서 왔는지 본다)."""

    def encode(self, img):
        n, h, w, _ = img.shape
        r = torch.nn.functional.avg_pool2d(img[..., 0].unsqueeze(1), 16)[:, 0]  # [N, H/16, W/16]
        frames = [r[:1]] + [r[1 + 4 * i:5 + 4 * i].mean(0, keepdim=True) for i in range((n - 1) // 4)]
        return torch.stack(frames, 1).unsqueeze(0).expand(1, 48, -1, -1, -1).clone()


# 참조 패널 latent: 첫 프레임은 [시작 이미지 | 패널], 나머지 프레임은 패널 자리만 원본. 패널 자리와 첫 프레임은 mask 0
start = torch.full((1, 64, 128, 3), 0.25)
ref = torch.full((1, 64, 64, 3), 0.75)
lat = kn.KidsytWanRefPanelLatent().build(FakeVAE(), start, ref_image=ref, width=128, height=64, panel_width=64, length=9,
                                         batch_size=2)[0]
x, m = lat["samples"], lat["noise_mask"]
assert x.shape == (2, 48, 3, 4, 12) and m.shape == (2, 1, 3, 4, 12)
assert (m[:, :, 0] == 0).all() and (m[:, :, 1:, :, 8:] == 0).all() and (m[:, :, 1:, :, :8] == 1).all()
assert torch.allclose(x[0, 0, 0, :, :8], torch.tensor(0.25)) and torch.allclose(x[0, 0, :, :, 8:], torch.tensor(0.75))
assert torch.allclose(x[0, 0, 1:, :, :8], torch.tensor(100.0))  # 생성할 자리: process_out(0)

# 끝 프레임(FLF): 마지막 latent 프레임의 화면 쪽을 끝 그림으로 고정한다 (패널 쪽은 그대로 패널). 가운데 프레임은 생성
end = torch.full((1, 64, 128, 3), 0.5)
lat = kn.KidsytWanRefPanelLatent().build(FakeVAE(), start, ref_image=ref, end_image=end, width=128, height=64, panel_width=64,
                                         length=9, batch_size=1)[0]
x, m2 = lat["samples"], lat["noise_mask"]
assert (m2[:, :, 0] == 0).all() and (m2[:, :, -1] == 0).all() and (m2[:, :, 1, :, :8] == 1).all()
assert torch.allclose(x[0, 0, -1, :, :8], torch.tensor(0.5)) and torch.allclose(x[0, 0, -1, :, 8:], torch.tensor(0.75))
assert torch.allclose(x[0, 0, 1, :, :8], torch.tensor(100.0))
# 패널 없이 끝 프레임만 (panel_width 0 또는 ref_image 없음): 화면 폭 그대로
for kw in ({"panel_width": 0, "ref_image": ref}, {"panel_width": 64}):
    lat = kn.KidsytWanRefPanelLatent().build(FakeVAE(), start, end_image=end, width=128, height=64, length=9, batch_size=1, **kw)[0]
    assert lat["samples"].shape == (1, 48, 3, 4, 8) and (lat["noise_mask"][:, :, 1] == 1).all()
    assert (lat["noise_mask"][:, :, 0] == 0).all() and (lat["noise_mask"][:, :, -1] == 0).all()
assert set(kn.KidsytWanRefPanelLatent.INPUT_TYPES()["optional"]) == {"ref_image", "end_image", "gutter_width"}
# 여백(gutter): [화면 8 | 여백 2 | 패널 4]. 첫·끝 프레임의 여백은 그림 오른쪽 끝 열을 늘린 것, 가운데 프레임의 여백은 생성.
# 패널 없이 끝 프레임만이면 여백도 없다 (경계가 없다)
edge = torch.full((1, 64, 128, 3), 0.25)
edge[:, :, -16:] = 0.6  # 오른쪽 끝 열 (FakeVAE는 16px 칸 평균이라 끝 칸이 이 값)
lat = kn.KidsytWanRefPanelLatent().build(FakeVAE(), edge, ref_image=ref, end_image=end, width=128, height=64, panel_width=64,
                                         length=9, batch_size=1, gutter_width=32)[0]
x, mg = lat["samples"], lat["noise_mask"]
assert x.shape == (1, 48, 3, 4, 14)
assert (mg[:, :, 1, :, :10] == 1).all() and (mg[:, :, :, :, 10:] == 0).all() and (mg[:, :, 0] == 0).all() and (mg[:, :, -1] == 0).all()
assert torch.allclose(x[0, 0, 0, :, 8:10], torch.tensor(0.6)) and torch.allclose(x[0, 0, 0, :, 10:], torch.tensor(0.75))
assert torch.allclose(x[0, 0, -1, :, 8:10], torch.tensor(0.5)) and torch.allclose(x[0, 0, 1, :, :10], torch.tensor(100.0))
lat = kn.KidsytWanRefPanelLatent().build(FakeVAE(), start, end_image=end, width=128, height=64, panel_width=0, length=9,
                                         batch_size=1, gutter_width=32)[0]
assert lat["samples"].shape == (1, 48, 3, 4, 8)

# 토큰별 시간값: mask를 2×2 패치로 줄여 토큰마다. 프레임 단위 mask면 ComfyUI 원래 계산(프레임 평균)과 같다
t = torch.tensor([500.0, 250.0])
ts = kn.token_timesteps(t, None, denoise_mask=m)
assert ts.shape == (2, 3 * 2 * 6)
tok = ts.reshape(2, 3, 2, 6)
assert (tok[:, 0] == 0).all() and (tok[0, 1:, :, 4:] == 0).all() and (tok[0, 1:, :, :4] == 500).all() and (tok[1, 2, 0, 0] == 250)
frame_mask = torch.ones(1, 1, 3, 4, 12)
frame_mask[:, :, 0] = 0
orig = (frame_mask.mean(dim=(1, 3, 4), keepdim=True) * t[:1].view(1, 1, 1, 1, 1)).reshape(1, -1)  # WAN22.process_timestep
assert torch.equal(kn.token_timesteps(t[:1], None, denoise_mask=frame_mask).reshape(1, 3, -1)[:, :, 0], orig)
assert kn.token_timesteps(t, None, denoise_mask=None) is t


class Patcher:
    def __init__(self):
        self.patches = {}

    def clone(self):
        c = Patcher()
        c.patches = dict(self.patches)
        return c

    def add_object_patch(self, name, obj):
        self.patches[name] = obj


base = Patcher()
patched = kn.KidsytWanTokenTimesteps().patch(base)[0]
assert patched.patches == {"process_timestep": kn.token_timesteps} and base.patches == {}

# GGUF + 모델 종류: ComfyUI-GGUF 로더가 모델을 만들 때 넘기는 메타데이터에 model_type을 넣고, 끝나면 원래 함수로 돌려놓는다
seen = []


def load_state_dict(sd, model_options={}, metadata=None, **kw):
    seen.append(json.loads(metadata["config"]))
    return "model"


comfy.sd.load_diffusion_model_state_dict = load_state_dict


class FakeGGUFLoader:
    def load_unet(self, unet_name):
        return (comfy.sd.load_diffusion_model_state_dict({}, model_options={}, metadata={"general.name": "x"}),)


nodes.NODE_CLASS_MAPPINGS = {"UnetLoaderGGUF": FakeGGUFLoader}
assert kn.KidsytUnetLoaderGGUFType.INPUT_TYPES()["required"]["unet_name"] == (["anim.gguf"],)
assert kn.KidsytUnetLoaderGGUFType().load("anim.gguf", "animate2") == ("model",)
assert seen == [{"transformer": {"model_type": "animate2"}}] and comfy.sd.load_diffusion_model_state_dict is load_state_dict
assert set(kn.NODE_CLASS_MAPPINGS) == {"KidsytWanRefPanelLatent", "KidsytWanTokenTimesteps", "KidsytUnetLoaderGGUFType"}

print("ok")

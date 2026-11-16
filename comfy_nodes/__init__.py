"""kidsyt용 ComfyUI 노드. setup.sh가 이 폴더를 ComfyUI/custom_nodes/kidsyt 로 연결한다 (바꾸면 ComfyUI 재시작).

KidsytWanRefPanelLatent: Wan 2.2 TI2V 5B 영상에 캐릭터 원본을 '참조 패널'로 붙인다 (학습 없는 in-context 방식).
- 화면(width) 오른쪽에 panel_width만큼 캔버스를 늘리고 캐릭터 원본 패널을 놓는다.
- 첫 프레임은 [시작 이미지 | 패널], 나머지 프레임은 패널 자리에만 원본을 넣고, 그 자리의 noise_mask를 0으로 둔다.
  Wan 2.2 5B는 토큰마다 시간값을 따로 받아서(mask 0 = 깨끗한 값) 영상이 끝날 때까지 패널은 원본 그대로 남고,
  모델은 생성하는 내내 같은 화면 안의 원본을 보고 그린다. 프레임이 지나며 캐릭터 생김새를 잊고 뭉개는 것을 줄이려는 것이다.
- 디코드한 뒤 ImageCrop으로 왼쪽 width만 남긴다 (workflows/i2v_ref.json).
- end_image를 주면 마지막 latent 프레임도 그 그림으로 고정한다 (FLF: 시작·끝 프레임 고정). Wan 2.2 5B는 이렇게 학습되지 않아
  공식 기능은 아니지만, 토큰별 시간값으로 끝 토큰을 '깨끗한 값'으로 주면 모델이 그 끝으로 가는 움직임을 그린다.
  파이프라인은 컷 안에서 다음 씬의 키프레임을 끝 그림으로 준다 (앞 씬의 뭉개진 마지막 프레임에서 잇지 않게).
- ref_image가 없거나 panel_width가 0이면 패널 없이 (끝 프레임만 고정할 때).
- gutter_width를 주면 화면과 패널 사이에 여백을 둔다 (패널이 있을 때만). 모델이 화면과 패널 경계에 그리는 칸막이 선(정식 단계
  cfg 5에서 거의 매 프레임, 3스텝 가속도 가끔)이 여백에 생겨 ImageCrop으로 잘린다.
Wan22ImageToVideoLatent(ComfyUI 기본 노드)와 같은 방식으로 latent·mask를 만든다.

KidsytWanTokenTimesteps: 위 패널이 제대로 동작하게 모델의 시간값 계산을 토큰 단위로 바꾼다.
ComfyUI의 Wan 2.2(WAN22.process_timestep)는 mask를 프레임마다 화면 전체 평균으로 줄여 시간값을 프레임 단위로만 준다.
그러면 패널(mask 0)이 들어간 프레임은 화면 쪽까지 시간값이 낮아져(예: 0.76배) 장면이 깨진다.
모델 본체(WanModel)는 토큰마다 다른 시간값을 받을 수 있어서(repeat_e), mask를 패치 크기(2×2)로 줄여 토큰마다 넘긴다.
mask가 프레임 단위(보통 i2v: 첫 프레임만 0)면 원래 계산과 결과가 같다.
"""

import torch

import comfy.latent_formats
import comfy.model_management
import comfy.utils


def _fit(image, width, height):
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)


def _pad_right(image, n):
    """[B, H, W, C] 그림 오른쪽에 끝 열을 n px 늘려 붙인다 (여백)."""
    return torch.cat((image, image[:, :, -1:].expand(-1, -1, n, -1)), dim=2) if n else image


class KidsytWanRefPanelLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "start_image": ("IMAGE",),
                "width": ("INT", {"default": 1024, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 576, "min": 32, "max": 8192, "step": 32}),
                "panel_width": ("INT", {"default": 320, "min": 0, "max": 4096, "step": 32}),  # 0이면 패널 없이
                "length": ("INT", {"default": 121, "min": 1, "max": 8192, "step": 4}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
            },
            "optional": {
                "ref_image": ("IMAGE",),  # 참조 패널 (없거나 panel_width 0이면 패널 없이)
                "end_image": ("IMAGE",),  # 끝 프레임 (FLF): 마지막 latent 프레임을 이 그림으로 고정한다
                # 화면과 패널 사이 여백 (패널이 있을 때만). 모델이 화면과 패널의 경계에 칸막이 선을 그려 화면 오른쪽 끝에 어두운 세로
                # 줄이 남았다 (정식 단계 cfg 5는 81프레임 중 74, 3스텝 가속도 가끔). 여백을 두면 그 선이 여백에 생기고 합성 때 잘린다
                "gutter_width": ("INT", {"default": 0, "min": 0, "max": 512, "step": 16}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "build"
    CATEGORY = "kidsyt"

    def build(self, vae, start_image, width, height, panel_width, length, batch_size, ref_image=None, end_image=None,
              gutter_width=0):
        device = comfy.model_management.intermediate_device()
        frames = (length - 1) // 4 + 1
        panel_width = panel_width if ref_image is not None else 0
        gutter = gutter_width if panel_width else 0
        w, wg, wp, h = width // 16, gutter // 16, panel_width // 16, height // 16  # Wan 2.2 VAE: 공간 16배, 시간 4배 압축
        ww = w + wg  # 화면 + 여백 (여백은 시작·끝 그림의 오른쪽 끝 열을 늘려 채우고, 가운데 프레임은 모델이 그린다)
        start = _pad_right(_fit(start_image[:1], width, height), gutter)
        latent = torch.zeros([1, 48, frames, h, ww + wp], device=device)
        mask = torch.ones([1, 1, frames, h, ww + wp], device=device)
        if wp:
            panel = _fit(ref_image[:1], panel_width, height)
            first = vae.encode(torch.cat((start, panel), dim=2)[:, :, :, :3])  # [1, 48, 1, h, ww + wp]
            # 나머지 프레임의 패널: 멈춰 있는 패널 영상을 인코딩한다 (Wan VAE는 첫 프레임과 그 뒤 4프레임 묶음을 다르게 인코딩한다)
            still = vae.encode(panel.repeat(length, 1, 1, 1)[:, :, :, :3])  # [1, 48, frames, h, wp]
            latent[:, :, 1:, :, ww:] = still[:, :, 1:frames].to(device)
            mask[:, :, :, :, ww:] = 0.0
        else:
            first = vae.encode(start[:, :, :, :3])
        latent[:, :, :1] = first.to(device)
        mask[:, :, :1] = 0.0
        if end_image is not None and frames > 1:
            # 끝 프레임: 마지막 latent 프레임(= 마지막 4프레임)을 끝 그림이 멈춰 있는 모습으로 고정한다. 첫 프레임 + 4프레임짜리
            # 정지 영상을 인코딩해 그 두 번째 latent를 쓴다 (첫 프레임만 따로 인코딩되는 Wan VAE 방식에 맞춘다)
            end = _pad_right(_fit(end_image[:1], width, height), gutter)
            tail = vae.encode(end.repeat(5, 1, 1, 1)[:, :, :, :3])  # [1, 48, 2, h, ww]
            latent[:, :, -1:, :, :ww] = tail[:, :, -1:].to(device)
            mask[:, :, -1:, :, :ww] = 0.0
        latent = comfy.latent_formats.Wan22().process_out(latent) * mask + latent * (1.0 - mask)
        return ({"samples": latent.repeat(batch_size, 1, 1, 1, 1), "noise_mask": mask.repeat(batch_size, 1, 1, 1, 1)},)


def token_timesteps(timestep, x=None, denoise_mask=None, patch=2, **kwargs):
    """mask [B, 1, T, H, W] → 토큰별 시간값 [B, T·(H/patch)·(W/patch)]. 토큰 순서는 WanModel이 펴는 순서(프레임, 세로, 가로)."""
    if denoise_mask is None:
        return timestep
    m = denoise_mask[:, :1, :, ::patch, ::patch]
    return (m * timestep.view([timestep.shape[0]] + [1] * (m.ndim - 1))).reshape(timestep.shape[0], -1)


class KidsytWanTokenTimesteps:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "kidsyt"

    def patch(self, model):
        m = model.clone()
        m.add_object_patch("process_timestep", token_timesteps)
        return (m,)


def _gguf_names():
    import folder_paths

    try:
        return folder_paths.get_filename_list("unet_gguf")  # ComfyUI-GGUF가 등록하는 폴더 (models/unet)
    except KeyError:
        return []


class KidsytUnetLoaderGGUFType:
    """GGUF 모델을 정한 종류(model_type)로 불러온다. Wan Animate 2처럼 텐서 이름만으로는 종류를 알 수 없는 모델용.
    ComfyUI는 Animate 2를 safetensors 메타데이터의 config(model_type: animate2)로 알아보는데 GGUF에는 그 칸이 없어서,
    기본 GGUF 로더로 부르면 오류 없이 Wan 2.1 I2V로 올라가 뼈대 영상을 무시한다. ComfyUI-GGUF 로더를 그대로 쓰되
    모델을 만들 때 넘기는 메타데이터에 종류를 넣어 준다."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": (_gguf_names(),), "model_type": ("STRING", {"default": "animate2"})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "kidsyt"

    def load(self, unet_name, model_type):
        import json

        import comfy.sd
        import nodes

        orig = comfy.sd.load_diffusion_model_state_dict

        def with_type(sd, model_options={}, metadata=None, **kwargs):
            metadata = dict(metadata or {})
            config = json.loads(metadata.get("config") or "{}")
            config.setdefault("transformer", {})["model_type"] = model_type
            metadata["config"] = json.dumps(config)
            return orig(sd, model_options=model_options, metadata=metadata, **kwargs)

        comfy.sd.load_diffusion_model_state_dict = with_type
        try:
            return nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]().load_unet(unet_name)
        finally:
            comfy.sd.load_diffusion_model_state_dict = orig


NODE_CLASS_MAPPINGS = {"KidsytWanRefPanelLatent": KidsytWanRefPanelLatent, "KidsytWanTokenTimesteps": KidsytWanTokenTimesteps,
                       "KidsytUnetLoaderGGUFType": KidsytUnetLoaderGGUFType}
NODE_DISPLAY_NAME_MAPPINGS = {"KidsytWanRefPanelLatent": "Wan 2.2 참조 패널 Latent (kidsyt)",
                              "KidsytWanTokenTimesteps": "Wan 2.2 토큰별 시간값 (kidsyt)",
                              "KidsytUnetLoaderGGUFType": "GGUF Unet 불러오기 + 모델 종류 (kidsyt)"}

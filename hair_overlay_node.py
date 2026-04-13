import torch
import numpy as np
from PIL import Image, ImageFilter


class HairEdgeOverlay:
    """
    얼굴 주변 머리카락에 에어브러시처럼 부드러운 색상 오버레이.
    얼굴 가까이 = 진하게, 멀어질수록 연하게 → 뒷머리는 거의 없음.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "overlay_r": ("INT", {"default": 255, "min": 0, "max": 255, "step": 1}),
                "overlay_g": ("INT", {"default": 50, "min": 0, "max": 255, "step": 1}),
                "overlay_b": ("INT", {"default": 60, "min": 0, "max": 255, "step": 1}),
                # 머리카락 밝기 임계값
                "dark_threshold": ("INT", {"default": 120, "min": 10, "max": 250, "step": 5}),
                # 얼굴 주변 범위 (작을수록 얼굴 바로 옆만)
                "face_range": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 3.0, "step": 0.05}),
                # 색상 강도
                "color_intensity": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 1.0, "step": 0.05}),
                # 에어브러시 부드러움
                "smoothness": ("INT", {"default": 30, "min": 5, "max": 100, "step": 5}),
                # 감쇠 커브 (높을수록 얼굴 근처만 집중)
                "falloff": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 5.0, "step": 0.5}),
                # 얼굴 감지
                "face_detect": (["auto_skin", "center_bias"],),
            },
            "optional": {
                "hair_mask": ("MASK",),
                "face_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "overlay_mask")
    FUNCTION = "apply_overlay"
    CATEGORY = "image/color"

    def _detect_face_center(self, img_np, method, h, w):
        if method == "auto_skin":
            img_pil = Image.fromarray(img_np)
            hsv_np = np.array(img_pil.convert("HSV"))
            hue = hsv_np[:, :, 0]
            sat = hsv_np[:, :, 1]
            val = hsv_np[:, :, 2]

            skin = (
                ((hue <= 30) | (hue >= 235)) &
                (sat >= 15) & (sat <= 200) &
                (val >= 60)
            )

            skin_pil = Image.fromarray(skin.astype(np.uint8) * 255, mode='L')
            skin_pil = skin_pil.filter(ImageFilter.MedianFilter(9))
            skin_pil = skin_pil.filter(ImageFilter.MaxFilter(7))
            skin_pil = skin_pil.filter(ImageFilter.MinFilter(7))
            skin_arr = np.array(skin_pil) > 128

            skin_upper = skin_arr.copy()
            skin_upper[int(h * 0.65):, :] = False

            if np.sum(skin_upper) > 50:
                ys, xs = np.where(skin_upper)
            elif np.sum(skin_arr) > 50:
                ys, xs = np.where(skin_arr)
            else:
                return w // 2, h // 3, w // 3, h // 3

            cx = int(np.mean(xs))
            cy = int(np.mean(ys))
            face_w = max(int(np.std(xs) * 3), w // 5)
            face_h = max(int(np.std(ys) * 3), h // 5)
            return cx, cy, face_w, face_h
        else:
            return w // 2, h // 3, w // 3, h // 3

    def apply_overlay(self, image, overlay_r, overlay_g, overlay_b,
                      dark_threshold, face_range, color_intensity,
                      smoothness, falloff, face_detect,
                      hair_mask=None, face_mask=None):

        batch_results = []
        batch_masks = []

        for i in range(image.shape[0]):
            img_np = (image[i].cpu().numpy() * 255).astype(np.uint8)
            h, w, _ = img_np.shape

            # === 1) 머리카락 마스크 ===
            if hair_mask is not None:
                if hair_mask.dim() == 3:
                    mask_np = hair_mask[i].cpu().numpy()
                else:
                    mask_np = hair_mask.cpu().numpy()
                if mask_np.shape != (h, w):
                    mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8))
                    mask_pil = mask_pil.resize((w, h), Image.BILINEAR)
                    hair_soft = np.array(mask_pil).astype(np.float32) / 255.0
                else:
                    hair_soft = mask_np.astype(np.float32)
            else:
                img_pil = Image.fromarray(img_np)
                hsv_np = np.array(img_pil.convert("HSV"))
                v_channel = hsv_np[:, :, 2].astype(np.float32)
                s_channel = hsv_np[:, :, 1].astype(np.float32)

                hair_hard = (v_channel <= dark_threshold) & (s_channel <= 150)
                hair_hard_uint8 = hair_hard.astype(np.uint8) * 255

                hp = Image.fromarray(hair_hard_uint8, mode='L')
                hp = hp.filter(ImageFilter.MaxFilter(5))
                hp = hp.filter(ImageFilter.MinFilter(5))
                hp = hp.filter(ImageFilter.MinFilter(3))
                hp = hp.filter(ImageFilter.MaxFilter(3))
                hp = hp.filter(ImageFilter.GaussianBlur(radius=min(smoothness // 4, 10)))
                hair_soft = np.array(hp).astype(np.float32) / 255.0

            # === 2) 얼굴 거리 기반 그라데이션 (핵심!) ===
            if face_mask is not None:
                if face_mask.dim() == 3:
                    fm_np = face_mask[i].cpu().numpy()
                else:
                    fm_np = face_mask.cpu().numpy()
                if fm_np.shape != (h, w):
                    fm_pil = Image.fromarray((fm_np * 255).astype(np.uint8))
                    fm_pil = fm_pil.resize((w, h), Image.BILINEAR)
                    fm_np = np.array(fm_pil).astype(np.float32) / 255.0

                fm_pil = Image.fromarray((fm_np * 255).astype(np.uint8), mode='L')
                expand = int(max(h, w) * face_range * 0.15)
                for _ in range(expand):
                    fm_pil = fm_pil.filter(ImageFilter.MaxFilter(5))
                fm_pil = fm_pil.filter(ImageFilter.GaussianBlur(radius=expand))
                face_prox = np.array(fm_pil).astype(np.float32) / 255.0
            else:
                cx, cy, fw, fh = self._detect_face_center(img_np, face_detect, h, w)

                y_coords, x_coords = np.mgrid[0:h, 0:w]
                rx = fw * face_range
                ry = fh * face_range

                # 정규화된 거리 (1.0 = 얼굴 가장자리)
                dist = np.sqrt(
                    ((x_coords - cx) / max(rx, 1)) ** 2 +
                    ((y_coords - cy) / max(ry, 1)) ** 2
                )

                # 거듭제곱 감쇠: 얼굴 근처 강하게 → 멀어지면 급격히 약해짐
                face_prox = np.clip(1.0 - dist, 0, 1) ** falloff

                fp_pil = Image.fromarray((face_prox * 255).astype(np.uint8), mode='L')
                fp_pil = fp_pil.filter(ImageFilter.GaussianBlur(radius=max(fw // 3, 15)))
                face_prox = np.array(fp_pil).astype(np.float32) / 255.0

            # === 3) 최종 마스크 = 머리카락 × 얼굴 거리 그라데이션 ===
            final_mask = hair_soft * face_prox

            # 에어브러시 블러
            fm_pil = Image.fromarray((final_mask * 255).astype(np.uint8), mode='L')
            fm_pil = fm_pil.filter(ImageFilter.GaussianBlur(radius=smoothness // 3))
            final_mask = np.array(fm_pil).astype(np.float32) / 255.0

            # 머리카락 밖으로 번지기 방지
            final_mask = final_mask * (hair_soft > 0.05).astype(np.float32)

            # === 4) 색상 추가 ===
            overlay_color = np.array([overlay_r, overlay_g, overlay_b], dtype=np.float32) / 255.0
            img_float = img_np.astype(np.float32) / 255.0

            alpha = final_mask[:, :, np.newaxis] * color_intensity
            result = img_float + overlay_color[np.newaxis, np.newaxis, :] * alpha
            result = np.clip(result, 0, 1)

            batch_results.append(torch.from_numpy(result).float())
            batch_masks.append(torch.from_numpy(final_mask).float())

        result_tensor = torch.stack(batch_results)
        mask_tensor = torch.stack(batch_masks)

        return (result_tensor, mask_tensor)


NODE_CLASS_MAPPINGS = {
    "HairEdgeOverlay": HairEdgeOverlay,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HairEdgeOverlay": "Hair Edge Color Overlay",
}

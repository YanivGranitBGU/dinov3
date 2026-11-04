# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging

import numpy as np
from PIL import Image
from torchvision.transforms import RandomResizedCrop as _RandomResizedCropV1
from torch import nn
import torchvision.transforms as v2

from dinov3.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, GaussianBlur, make_normalize_transform

logger = logging.getLogger("dinov3")


class TimeAxisResizedCrop:
    """RandomResizedCrop restricted to the TIME axis of a scalogram.

    On a Morlet scalogram the axes are not interchangeable: columns are time,
    rows are wavelet scale. Standard RandomResizedCrop crops and rescales BOTH,
    so it teaches the model to be invariant to frequency -- but frequency is
    often the label (a device's duty cycle, a pulse rate). It also applies
    ratio=(3/4, 4/3), independently warping the time and frequency axes by up
    to 33%.

    This keeps every row (the full frequency range, unrescaled) and samples a
    random time window, so the views still differ -- which DINO needs -- without
    touching the frequency axis. `scale` is a fraction of the DURATION here, not
    of the area, since only one axis is being cropped.
    """

    def __init__(self, size, scale=(0.32, 1.0), interpolation=v2.InterpolationMode.BICUBIC):
        self.size = size
        self.scale = scale
        self.interpolation = interpolation

    def __call__(self, img):
        width, height = img.size  # PIL is (W, H) = (time, scale)
        frac = float(np.random.uniform(self.scale[0], self.scale[1]))
        w = max(1, int(round(width * frac)))
        x0 = int(np.random.randint(0, width - w + 1))
        img = img.crop((x0, 0, x0 + w, height))  # full height => full frequency axis
        return v2.functional.resize(img, [self.size, self.size], interpolation=self.interpolation)


class BandAwareResizedCrop:
    """RandomResizedCrop over the scalogram body, with the magnitude band re-attached
    from the SAME time window.

    The band (top `band_frac` of the image) encodes per-patch mean/spread of the raw
    series -- information the scalogram itself cannot carry. Baking it into the image
    and then cropping normally forces a bad trade: 2D crops cut it out of most views,
    while TimeAxisResizedCrop keeps it in every view but never varies the frequency
    axis, which measurably degrades the representation over 30 epochs (run 21431825
    fell 80.53 -> 79.42 while the 2D-crop run 21431824 plateaued at 80.97).

    Cropping the two parts separately breaks that trade:
      * the body gets an ordinary RandomResizedCrop, so views still differ in BOTH axes
      * the band is sliced to the body crop's own column range, so every view carries a
        band -- and a DIFFERENT one, since two crops of different time windows hold
        different statistics. It cannot be copied across views to satisfy the DINO
        matching objective the way a shared global strip can.

    This mirrors MantisV2 (arXiv 2602.17868 sec. 2), whose patch-wise statistics
    describe the content each token actually contains rather than a fixed strip.
    """

    def __init__(self, size, scale=(0.32, 1.0), band_frac=0.0625, interpolation=v2.InterpolationMode.BICUBIC):
        self.size = int(size)
        self.scale = scale
        self.band_frac = float(band_frac)
        self.interpolation = interpolation
        # One output row count for the band at every crop size, so a local (96px) and a
        # global (224px) view agree on where the band ends and the scalogram begins.
        self.band_out = max(1, int(round(self.size * self.band_frac)))

    def __call__(self, img):
        width, height = img.size
        band_rows = max(1, int(round(height * self.band_frac)))
        band = img.crop((0, 0, width, band_rows))
        body = img.crop((0, band_rows, width, height))

        i, j, h, w = _RandomResizedCropV1.get_params(body, list(self.scale), [3.0 / 4.0, 4.0 / 3.0])
        # Vertical extent of the body crop as a fraction of the body height (top, height). The
        # band loss (dinov3/train/band_loss.py) uses it to map each output patch row back to an
        # ABSOLUTE wavelet-scale position, so "band k" means the same frequencies in every view.
        self.last_geom = (i / body.height, h / body.height)
        body_out = v2.functional.resized_crop(
            body, i, j, h, w, [self.size - self.band_out, self.size], interpolation=self.interpolation
        )
        band_out = v2.functional.resize(
            band.crop((j, 0, j + w, band_rows)), [self.band_out, self.size], interpolation=self.interpolation
        )
        out = Image.new(img.mode, (self.size, self.size))
        out.paste(band_out, (0, 0))
        out.paste(body_out, (0, self.band_out))
        return out


class DataAugmentationDINO(object):
    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        gram_teacher_crops_size=None,
        gram_teacher_no_distortions=False,
        teacher_no_color_jitter=False,
        local_crops_subset_of_global_crops=False,
        patch_size=16,
        share_color_jitter=False,
        horizontal_flips=True,
        preserve_channel_semantics=False,
        time_axis_crops=False,
        photometric_jitter=True,
        band_frac=0.0,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size
        self.gram_teacher_crops_size = gram_teacher_crops_size
        self.gram_teacher_no_distortions = gram_teacher_no_distortions
        self.teacher_no_color_jitter = teacher_no_color_jitter
        self.local_crops_subset_of_global_crops = local_crops_subset_of_global_crops
        self.patch_size = patch_size
        self.share_color_jitter = share_color_jitter
        self.preserve_channel_semantics = preserve_channel_semantics
        self.mean = mean
        self.std = std

        logger.info("###################################")
        logger.info("Using data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"gram_crops_size: {gram_teacher_crops_size}")
        logger.info(f"gram_teacher_no_distortions: {gram_teacher_no_distortions}")
        logger.info(f"teacher_no_color_jitter: {teacher_no_color_jitter}")
        logger.info(f"local_crops_subset_of_global_crops: {local_crops_subset_of_global_crops}")
        logger.info(f"patch_size if local_crops_subset_of_global_crops: {patch_size}")
        logger.info(f"share_color_jitter: {share_color_jitter}")
        logger.info(f"horizontal flips: {horizontal_flips}")
        logger.info(f"preserve_channel_semantics: {preserve_channel_semantics}")
        logger.info(f"time_axis_crops: {time_axis_crops}")
        logger.info(f"photometric_jitter: {photometric_jitter}")
        logger.info(f"band_frac: {band_frac}")
        logger.info("###################################")

        # Global crops and gram teacher crops can have different sizes. We first take a crop of the maximum size
        # and then resize it to the desired size for global and gram teacher crops.
        global_crop_max_size = max(global_crops_size, gram_teacher_crops_size if gram_teacher_crops_size else 0)

        # random resized crop and flip
        # time_axis_crops keeps the frequency axis intact; see TimeAxisResizedCrop.
        # band_frac > 0 wins over time_axis_crops: it delivers the band in every view
        # (the reason time_axis_crops existed) while keeping 2D crop diversity.
        _crop_global = (
            BandAwareResizedCrop(global_crop_max_size, scale=global_crops_scale, band_frac=band_frac)
            if band_frac > 0
            else TimeAxisResizedCrop(global_crop_max_size, scale=global_crops_scale)
            if time_axis_crops
            else v2.RandomResizedCrop(
                global_crop_max_size,
                scale=global_crops_scale,
                interpolation=v2.InterpolationMode.BICUBIC,
            )
        )
        self._crop_global = _crop_global
        self.geometric_augmentation_global = v2.Compose(
            [
                _crop_global,
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        resize_global = nn.Identity()  # Resize transform applied to global crops after random crop
        self.resize_global_post_transf = (
            nn.Identity()
        )  # Resize transform applied to global crops after all other transforms
        self.resize_gram_teacher = None  # Resize transform applied to crops for gram teacher
        if gram_teacher_crops_size is not None:
            # All resize transforms will do nothing if the crop size is already the desired size.
            if gram_teacher_no_distortions:
                # When there a no distortions for the gram teacher crop, we can resize before the distortions.
                # This is the preferred order, because it keeps the image size for the augmentations consistent,
                # which matters e.g. for GaussianBlur.
                resize_global = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )
            else:
                # When there a no distortions for the gram teacher crop, we need to resize after the distortions,
                # because the distortions are shared between global and gram teacher crops.
                self.resize_global_post_transf = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )

            self.resize_gram_teacher = v2.Resize(
                gram_teacher_crops_size,
                interpolation=v2.InterpolationMode.BICUBIC,
            )

        _crop_local = (
            BandAwareResizedCrop(local_crops_size, scale=local_crops_scale, band_frac=band_frac)
            if band_frac > 0
            else TimeAxisResizedCrop(local_crops_size, scale=local_crops_scale)
            if time_axis_crops
            else v2.RandomResizedCrop(
                local_crops_size,
                scale=local_crops_scale,
                interpolation=v2.InterpolationMode.BICUBIC,
            )
        )
        self._crop_local = _crop_local
        self.geometric_augmentation_local = v2.Compose(
            [
                _crop_local,
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        # color distortions / blurring
        #
        # preserve_channel_semantics: the three channels carry distinct, signed
        # physical quantities rather than a color (morlet_channels="phase" packs
        # [log1p|W|, Re(W), Im(W)]), so every augmentation that mixes or inverts
        # channels destroys information instead of adding invariance:
        #   - RandomGrayscale collapses them to 0.299*|W| + 0.587*Re + 0.114*Im
        #   - hue rotates the channels into each other, saturation pulls them together
        #   - RandomSolarize inverts pixels above the threshold, which maps a positive
        #     Re/Im to a negative one -- it flips the sign the channels exist to encode
        # On an achromatic (replicated) image all four are near no-ops, which is why
        # they were harmless until now. Brightness/contrast are kept: they rescale all
        # channels together rather than mixing them.
        # photometric_jitter=False additionally drops brightness/contrast. They rescale
        # intensity, which is harmless for a scalogram (contrast is already normalized away)
        # but destroys a magnitude_band: there the pixel VALUE is the encoded measurement,
        # so a random gain is a random corruption of the very quantity the band carries.
        brightness = 0.4 if photometric_jitter else 0.0
        contrast = 0.4 if photometric_jitter else 0.0
        saturation = 0.0 if preserve_channel_semantics else 0.2
        hue = 0.0 if preserve_channel_semantics else 0.1
        grayscale_p = 0.0 if preserve_channel_semantics else 0.2
        solarize_p = 0.0 if preserve_channel_semantics else 0.2
        color_jittering = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)],
                    p=0.0 if (not photometric_jitter and saturation == 0.0 and hue == 0.0) else 0.8,
                ),
                v2.RandomGrayscale(p=grayscale_p),
            ]
        )

        global_transfo1_extra = GaussianBlur(p=1.0)

        global_transfo2_extra = v2.Compose(
            [
                GaussianBlur(p=0.1),
                v2.RandomSolarize(threshold=128, p=solarize_p),
            ]
        )

        local_transfo_extra = GaussianBlur(p=0.5)

        # normalization
        self.normalize = v2.Compose(
            [
                # v2.ToImage(),
                # v2.ToDtype(torch.float32, scale=True),
                v2.ToTensor(),
                make_normalize_transform(mean=mean, std=std),
            ]
        )

        if self.share_color_jitter:
            self.color_jittering = color_jittering
            self.global_transfo1 = v2.Compose([resize_global, global_transfo1_extra, self.normalize])
            self.global_transfo2 = v2.Compose([resize_global, global_transfo2_extra, self.normalize])
            self.local_transfo = v2.Compose([local_transfo_extra, self.normalize])
        else:
            self.global_transfo1 = v2.Compose([resize_global, color_jittering, global_transfo1_extra, self.normalize])
            self.global_transfo2 = v2.Compose([resize_global, color_jittering, global_transfo2_extra, self.normalize])
            self.local_transfo = v2.Compose([color_jittering, local_transfo_extra, self.normalize])

    def __call__(self, image):
        output = {}
        output["weak_flag"] = True  # some residual from mugs

        if self.share_color_jitter:
            image = self.color_jittering(image)

        # global crops:
        im1_base = self.geometric_augmentation_global(image)
        global_crop_1_transf = self.global_transfo1(im1_base)
        global_crop_1 = self.resize_global_post_transf(global_crop_1_transf)

        geom_g1 = getattr(self._crop_global, "last_geom", None)

        im2_base = self.geometric_augmentation_global(image)
        global_crop_2_transf = self.global_transfo2(im2_base)
        global_crop_2 = self.resize_global_post_transf(global_crop_2_transf)
        geom_g2 = getattr(self._crop_global, "last_geom", None)

        output["global_crops"] = [global_crop_1, global_crop_2]
        if geom_g1 is not None:
            output["global_crops_geom"] = [geom_g1, geom_g2]

        # global crops for teacher:
        if self.teacher_no_color_jitter:
            output["global_crops_teacher"] = [
                self.normalize(im1_base),
                self.normalize(im2_base),
            ]
        else:
            output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        if self.gram_teacher_crops_size is not None:
            # crops for gram teacher:
            if self.gram_teacher_no_distortions:
                gram_crop_1 = self.normalize(self.resize_gram_teacher(im1_base))
                gram_crop_2 = self.normalize(self.resize_gram_teacher(im2_base))
            else:
                gram_crop_1 = self.resize_gram_teacher(global_crop_1_transf)
                gram_crop_2 = self.resize_gram_teacher(global_crop_2_transf)
            output["gram_teacher_crops"] = [gram_crop_1, gram_crop_2]

        # local crops:
        if self.local_crops_subset_of_global_crops:
            _local_crops = [self.local_transfo(im1_base) for _ in range(self.local_crops_number // 2)] + [
                self.local_transfo(im2_base) for _ in range(self.local_crops_number // 2)
            ]

            local_crops = []
            offsets = []
            gs = self.global_crops_size
            ls = self.local_crops_size
            for img in _local_crops:
                rx, ry = np.random.randint(0, (gs - ls) // self.patch_size, 2) * self.patch_size
                local_crops.append(img[:, rx : rx + ls, ry : ry + ls])
                offsets.append((rx, ry))

            output["local_crops"] = local_crops
            output["offsets"] = offsets
        else:
            local_crops, local_geom = [], []
            for _ in range(self.local_crops_number):
                local_crops.append(self.local_transfo(self.geometric_augmentation_local(image)))
                local_geom.append(getattr(self._crop_local, "last_geom", None))
            output["local_crops"] = local_crops
            output["offsets"] = ()
            if local_geom and local_geom[0] is not None:
                output["local_crops_geom"] = local_geom

        return output

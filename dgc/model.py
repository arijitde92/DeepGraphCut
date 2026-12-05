import monai

from . import config as C


def build_unet():
    """3D residual UNet used to produce the tumour probability map."""
    return monai.networks.nets.UNet(
        spatial_dims=3,
        in_channels=C.N_CHANNELS,
        out_channels=C.N_CLASSES,
        channels=C.UNET_CHANNELS,
        strides=C.UNET_STRIDES,
        num_res_units=C.UNET_NUM_RES_UNITS,
    )

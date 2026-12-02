import argparse
from car_insurance_sba.training.segmentation import train_segmentation

p = argparse.ArgumentParser(description="Train U-Net or TorchVision DeepLabV3 segmentation on permissioned CarDD data.")
p.add_argument("--annotations", required=True)
p.add_argument("--images-dir", required=True)
p.add_argument("--manifest", required=True)
p.add_argument("--architecture", choices=["unet", "deeplabv3plus"], default="unet")
p.add_argument("--image-size", type=int, default=384)
p.add_argument("--batch-size", type=int, default=2)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--learning-rate", type=float, default=3e-4)
p.add_argument("--num-workers", type=int, default=0)
p.add_argument("--pretrained-backbone", action="store_true", help="Use ImageNet pretrained ResNet-50 weights for DeepLabV3+; requires network/cache.")
p.add_argument("--output", default="models/checkpoints/unet_cardd.pt")
p.add_argument(
    "--evaluate-test",
    action="store_true",
    help="Evaluate the held-out test split after training. Use only once for final evaluation after model choices are frozen.",
)
p.add_argument(
    "--loss-mode",
    choices=["ce", "weighted_ce", "weighted_ce_dice"],
    default="ce",
    help="Loss function: standard cross-entropy, class-weighted cross-entropy, or weighted CE plus foreground Dice loss.",
)
p.add_argument(
    "--class-weights",
    default="0.25,0.88,0.88,3.0,0.70,1.19,1.34",
    help="Seven comma-separated weights in CLASS_NAMES order: background,dent,scratch,crack,glass_shatter,lamp_broken,tire_flat.",
)
a = p.parse_args()
train_segmentation(
    a.annotations,
    a.images_dir,
    a.manifest,
    a.architecture,
    a.image_size,
    a.batch_size,
    a.epochs,
    a.learning_rate,
    a.output,
    a.num_workers,
    a.pretrained_backbone,
    a.evaluate_test,
    a.loss_mode,
    [float(value.strip()) for value in a.class_weights.split(",")],
)

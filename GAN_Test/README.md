# GAN Testing

This directory contains the scripts for testing the trained GAN models.

## Testing

To test a trained model, use the `test.py` script. This script will load a trained model, run it on a test dataset, and save the generated images. It will also calculate and print the average PSNR and SSIM scores.

### Usage

```bash
python GAN_Test/test.py --load_name <path_to_your_trained_model> --baseroot <path_to_your_test_dataset> --save_name <path_to_your_results_directory>
```

### Arguments

*   `--load_name`: The path to the trained generator model. The models are saved in the `models/` directory. For example: `models/KPN_rainy_image_epoch10_bs16_generator.pth`.
*   `--baseroot`: The path to the test dataset. For the RealRain-1k-H dataset, this should be `/kaggle/input/realrain/RealRain-1k/RealRain-1k-H/`.
*   `--save_name`: The directory where the generated images will be saved. For example: `results/RealRain-1k-H`.

### Example

```bash
python GAN_Test/test.py --load_name models/KPN_rainy_image_epoch10_bs16_generator.pth --baseroot /kaggle/input/realrain/RealRain-1k/RealRain-1k-H/ --save_name results/RealRain-1k-H
```

This command will load the model trained for 10 epochs, run it on the RealRain-1k-H test set, and save the results in the `results/RealRain-1k-H` directory.

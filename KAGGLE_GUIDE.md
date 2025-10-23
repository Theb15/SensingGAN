# Kaggle Guide

This guide provides step-by-step instructions on how to use this solution in a Kaggle Notebook.

## 1. Upload the Code

1.  **Create a new Kaggle Notebook:** Go to [Kaggle](https://www.kaggle.com/) and create a new notebook.
2.  **Upload the code:** In the "File" menu, select "Upload Notebook" and upload the `.ipynb` file. Alternatively, you can create a new notebook and upload the entire repository as a dataset.

## 2. Add the Dataset

1.  **Add your dataset:** In the right-hand panel, click on "Add Data" and select your "RealRain" dataset.
2.  **Set the dataset path:** The dataset will be available at `/kaggle/input/realrain/`. The training script is already configured to use this path, so you don't need to change anything.

## 3. Configure the Environment

1.  **Enable GPUs:** In the right-hand panel, under "Settings", make sure that "GPU" is selected as the accelerator. This will significantly speed up the training process.
2.  **Install dependencies:** The first time you run the notebook, you will need to install the required dependencies. You can do this by running the following command in a code cell:

    ```bash
    !pip install numpy torch torchvision scikit-image opencv-python
    ```

## 4. Run the Training

1.  **Modify `train.sh` (if needed):** The `train.sh` script is already configured to run with the RealRain-1k-H dataset. However, you can modify the script to change the training parameters, such as the number of epochs or the learning rate.
2.  **Run the training script:** To start the training, run the following command in a code cell:

    ```bash
    !bash GAN_Training/train.sh
    ```

    This will start the training process. The output will be displayed in the notebook, and the trained models will be saved in the `models/` directory.

## 5. Test the Model

1.  **Open the `test.py` script:** The `GAN_Test/test.py` script is used to test the trained models.
2.  **Modify the script (if needed):** You can modify the script to change the model to be loaded or the test dataset.
3.  **Run the test script:** To run the test, execute the following command in a code cell:

    ```bash
    !python GAN_Test/test.py --load_name <path_to_your_trained_model> --baseroot <path_to_your_test_dataset> --save_name <path_to_your_results_directory>
    ```

    Replace the placeholders with the actual paths. For example:

    ```bash
    !python GAN_Test/test.py --load_name models/KPN_rainy_image_epoch10_bs16_generator.pth --baseroot /kaggle/input/realrain/RealRain-1k/RealRain-1k-H/ --save_name results/RealRain-1k-H
    ```

    This will load the trained model, run it on the test set, and save the generated images in the `results/RealRain-1k-H` directory. The average PSNR and SSIM scores will be printed in the output.

## 6. Download the Results

1.  **Locate the files:** The trained models are saved in the `models/` directory, and the generated images are saved in the `results/` directory.
2.  **Download the files:** In the right-hand panel, under "Data", you will find the "Output" section. You can download the files from there.

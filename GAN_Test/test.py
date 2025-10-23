import time
import argparse
import os
import torch
import numpy as np
import cv2
from skimage.measure import compare_ssim

import utils
import dataset

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')

if __name__ == "__main__":
    # ----------------------------------------
    #        Initialize the parameters
    # ----------------------------------------
    parser = argparse.ArgumentParser()
    # GPU parameters
    parser.add_argument('--no_gpu', type=str2bool, default=False, help='True for CPU')
    # Saving, and loading parameters
    parser.add_argument('--save_name', type=str, default='./results/RealRain-1k-H', help='save the generated with certain epoch')
    parser.add_argument('--load_name', type=str, default='./models/KPN_rainy_image_epoch250_bs16_generator.pth', help='load the pre-trained model with certain epoch')
    parser.add_argument('--test_batch_size', type=int, default=1, help='size of the batches')
    parser.add_argument('--num_workers', type=int, default=1, help='number of workers')
    # Initialization parameters
    parser.add_argument('--color', type=str2bool, default=True, help='input type')
    parser.add_argument('--burst_length', type=int, default=1, help='number of photos used in burst setting')
    parser.add_argument('--blind_est', type=str2bool, default=True, help='variance map')
    parser.add_argument('--kernel_size', type=list, default=[3], help='kernel size')
    parser.add_argument('--sep_conv', type=str2bool, default=False, help='simple output type')
    parser.add_argument('--channel_att', type=str2bool, default=False, help='channel wise attention')
    parser.add_argument('--spatial_att', type=str2bool, default=False, help='spatial wise attention')
    parser.add_argument('--upMode', type=str, default='bilinear', help='upMode')
    parser.add_argument('--core_bias', type=str2bool, default=False, help='core_bias')
    parser.add_argument('--init_type', type=str, default='xavier', help='initialization type of generator')
    parser.add_argument('--init_gain', type=float, default=0.02, help='initialization gain of generator')
    # Dataset parameters
    parser.add_argument('--baseroot', type=str, default='/kaggle/input/realrain/RealRain-1k/RealRain-1k-H/', help='images baseroot')
    parser.add_argument('--crop', type=str2bool, default=False, help='whether to crop input images')
    parser.add_argument('--crop_size', type=int, default=512, help='single patch size')
    parser.add_argument('--geometry_aug', type=str2bool, default=False, help='geometry augmentation (scaling)')
    parser.add_argument('--angle_aug', type=str2bool, default=False, help='geometry augmentation (rotation, flipping)')
    parser.add_argument('--scale_min', type=float, default=1, help='min scaling factor')
    parser.add_argument('--scale_max', type=float, default=1, help='max scaling factor')
    parser.add_argument('--add_noise', type=str2bool, default=False, help='whether to add noise to input images')
    parser.add_argument('--mu', type=int, default=0, help='Gaussian noise mean')
    parser.add_argument('--sigma', type=int, default=30, help='Gaussian noise variance: 30 | 50 | 70')
    opt = parser.parse_args()
    print(opt)

    # ----------------------------------------
    #                   Test
    # ----------------------------------------
    # Initialize
    if opt.no_gpu:
        generator = utils.create_generator(opt)
    else:
        generator = utils.create_generator(opt).cuda()

    test_dataset = dataset.DenoisingValDataset(opt)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=opt.test_batch_size, shuffle=False, num_workers=opt.num_workers, pin_memory=True)
    sample_folder = opt.save_name
    utils.check_path(sample_folder)

    psnr_sum, ssim_sum, eval_cnt = 0, 0, 0

    # forward
    for i, (true_input, true_target, height_origin, width_origin) in enumerate(test_loader):

        # To device
        if not opt.no_gpu:
            true_input = true_input.cuda()
            true_target = true_target.cuda()

        # Forward propagation
        with torch.no_grad():
            fake_target, _ = generator(true_input, true_input)

        # Save
        img_list = [true_input, fake_target, true_target]
        name_list = ['in', 'pred', 'gt']
        sample_name = '%d' % (i+1)
        utils.save_sample_png(sample_folder=sample_folder, sample_name=sample_name, img_list=img_list, name_list=name_list, pixel_max_cnt=255, height=height_origin, width=width_origin)

        # Evaluation
        img_pred_recover = utils.recover_process(fake_target, height=height_origin, width=width_origin)
        img_gt_recover = utils.recover_process(true_target, height=height_origin, width=width_origin)

        psnr_sum += utils.psnr(img_pred_recover, img_gt_recover)
        ssim_sum += compare_ssim(img_gt_recover, img_pred_recover, multichannel=True, data_range=255)

        eval_cnt += 1
        print(f'The {i}-th iteration')

    psnr_ave = psnr_sum / eval_cnt
    ssim_ave = ssim_sum / eval_cnt

    print(f'Average PSNR: {psnr_ave}, Average SSIM: {ssim_ave}')

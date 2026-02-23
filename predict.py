import argparse
from model.model import generate_model
import paddle
import os
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
import imageio
import cv2
import warnings


def main(args):
    
    warnings.filterwarnings("ignore", category=Warning)
    paddle.device.set_device(paddle.device.get_device())

    layer = args.model_layer
    # 模型权重放在项目根目录下的 models 目录中，例如：models/resnet3d_18/best_model.pdparams
    model_path = os.path.join('models', f'resnet3d_{layer}', 'best_model.pdparams')

    
    data_path = args.data_path
    path = ''
    if data_path.find('S1') > -1:
        path = os.path.join('data', 'Testset', 'test_S1')
    elif data_path.find('S2') > -1:
        path = os.path.join('data', 'Testset', 'test_S2')
    elif data_path.find('S3') > -1:
        path = os.path.join('data', 'Testset', 'test_S3')
        layer = 34
        model_path = os.path.join('models', 'resnet3d_34_S3', 'best_model.pdparams')
    
    resnet3d = generate_model(layer)
    model = paddle.Model(resnet3d)
    
    #加载训练好的模型
    model.load(model_path)
    
    mat_path = os.path.join(path, data_path)

    mat = sio.matlab.loadmat(mat_path, verify_compressed_data_integrity=False)
    data = mat['radar_data_sequence']
    data = np.array(data)
    data = data.astype('float32')

    img = data
    img= np.expand_dims(img, axis=0)
    result = model.predict_batch(img)
    #经过Softmax 转换成【0,1】范围的概率，每个类别的概率相加等于1
    pred_score = paddle.squeeze(paddle.nn.Softmax()(paddle.to_tensor(result))).numpy()
    index = np.argmax(result)
    ture_idx_class = ['', '张开双臂', '打拳', '静坐', '踢腿', '坐下', '站立', '向前走', '向左走', '向右走', '挥手']
    idx_class = ['张开双臂', '挥手', '打拳', '静坐', '踢腿', '坐下', '站立', '向前走', '向左走', '向右走']
    
    ture_index = data_path.split('/')[0]
    ture_index = ture_index[1:]
    ture_index = int(ture_index)
    
    print('真实动作:', ture_idx_class[ture_index])
    print('预测动作:', idx_class[index])
    
    # 预测结果与可视化文件统一保存到 data/predict 目录
    os.makedirs(os.path.join('data', 'predict'), exist_ok=True)
    with open(os.path.join('data', 'predict', 'predtxt.txt'), 'w') as f:
        # f.write(idx_class[index])  #文件的写操作
        f.write("真实动作:{}\n预测动作:{}".format(ture_idx_class[ture_index], idx_class[index]))
        
    
    
    # 保存40张图片
    x = np.max(data, axis=2)

    # 中间可视化图片保存到 data/img 目录
    img_dir = os.path.join('data', 'img')
    os.makedirs(img_dir, exist_ok=True)
    for i in range(40):
        img_rote = ndimage.rotate(x[i], 90)
        plt.imshow(img_rote)
        plt.savefig(os.path.join(img_dir, f'{i}.png'))

    img_paths = [os.path.join(img_dir, f"{i}.png") for i in range(40)]
    
#     # 转gif
#     gif_images = []
#     for path in img_paths:
#         gif_images.append(imageio.imread(path))

#     save_path = "autodl-tmp/ResNet3D/data/predict/test.gif"
#     imageio.mimsave(save_path,gif_images,duration=200)
    
    
    # 转视频
    img_paths = [os.path.join(img_dir, f"{i}.png") for i in range(40)]
    output_file = os.path.join('data', 'predict', 'test.webm')
    fps = 5  # 设置帧率，可以根据需要调整

    # fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fourcc = cv2.VideoWriter_fourcc(*'VP80')
    video = cv2.VideoWriter(output_file, fourcc, fps, (640, 480))

    # 将每张图片写入视频
    for img_path in img_paths:
        img = cv2.imread(img_path)
        video.write(img)

    # 释放资源
    video.release()

    
    
    print('over')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_layer', type=int, default=18)
    parser.add_argument('--data_path', type=str, default=r'A1/A1_H6_S1_1.mat')
    
    # cd autodl-tmp/ResNet3D
    # python autodl-tmp/ResNet3D/predict.py --data_path A10/A10_H6_S1_2.mat
    
    args = parser.parse_args()
    main(args)

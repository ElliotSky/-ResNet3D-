import torch
import torchvision.transforms as transforms
import torch.utils.data as data
import os
import pickle
import pdb
import numpy as np
from PIL import Image

import scipy
import scipy.io as sio
import scipy.ndimage
import scipy.sparse

import tarfile
from io import BytesIO


class SeqVolumeDataset(data.Dataset):
    # tar_fn传入数据集地址(./Trainset/train)
    # list_fn传入标注文件地址(./Trainset/train_label.tet)
    def __init__(self, tar_fn, list_fn, seq_len, w=64, h=64, d=64):
        self.tar_fn = tar_fn
        self.list_fn = list_fn
        self.seq_len = seq_len
        self.samples = self.load_list(list_fn)
        self.w = w
        self.h = h
        self.d = d
        self.rotation = True

    def load_list(self, list_fn):
        print(list_fn)
        samples = []
        with open(list_fn, 'r') as fid:
            for aline in fid:
                parts = aline.strip().split(' ')
                samples.append((parts[0], int(parts[1])))
        print(samples)
        return samples

    def __getitem__(self, index):
        """Returns one data pair (image and caption)."""

        sample = self.samples[index]
        lbl = sample[1]

        path_mat = os.path.join(self.tar_fn, sample[0])
        # print(path_mat)
        mat = sio.loadmat(path_mat)

        # (40, 64, 64, 64)
        data = mat['radar_data_sequence']
        data = data.astype('float32')

        return torch.from_numpy(data), torch.LongTensor([lbl])

    def __len__(self):
        return len(self.samples)


# def collate_fn(data):
    """Creates mini-batch tensors from the list of tuples (image, caption).

    We should build custom collate_fn rather than using default collate_fn,
    because merging caption (including padding) is not supported in default.

    Args:
        data: list of tuple (image, caption).
            - image: torch tensor of shape (3, 256, 256).
            - caption: torch tensor of shape (?); variable length.

    Returns:
        images: torch tensor of shape (batch_size, 3, 256, 256).
        targets: torch tensor of shape (batch_size, padded_length).
        lengths: list; valid length for each padded caption.
    # """
    # images, lbls = zip(*data)
    # # Merge images (from tuple of 3D tensor to 4D tensor).
    # images = torch.stack(images, 0)
    # return images, torch.stack(lbls, 0).squeeze(1)


def get_loader(tar_fn, list_fn, seq_len, num_workers=1, batch_size=10, w=64, h=64, d=64, shuffle=True):
    """Returns torch.utils.data.DataLoader for custom coco dataset."""
    video_ds = SeqVolumeDataset(tar_fn=tar_fn,
                                list_fn=list_fn,
                                seq_len=seq_len,
                                w=w,
                                h=h,
                                d=d)

    data_loader = torch.utils.data.DataLoader(dataset=video_ds,
                                              batch_size=batch_size,
                                              shuffle=shuffle,
                                              num_workers=num_workers,
                                              collate_fn=None)
    return data_loader


if __name__ == '__main__':
    video_ds = SeqVolumeDataset(tar_fn=r'./data/Trainset/train',
                                list_fn=r'./data/Trainset/train_label.txt',
                                seq_len=10)
    # tar_fn=r'./data/Trainset/train'
    # list_fn=r'./data/Trainset/train_label.txt'
    # seq_len=10
    # video_ds = get_loader(tar_fn, list_fn, seq_len, num_workers=1, batch_size=1, w=64, h=64, d=64, shuffle=True)

    for i in range(len(video_ds)):
        print(video_ds[i][1])
        # print(video_ds[0][0])

    # print(video_ds[0][0].shape)

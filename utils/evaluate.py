import sys
import numpy as np
import torch


class Evaluator(object):
    def __init__(self, num_class, device):
        self.device = device
        self.num_class = num_class # 100
        self.confusion_matrix = torch.zeros((self.num_class,) * 2).to(self.device) # a zero matrix of 100*100

    def Acc(self, session_class):
        confusion_matrix = self.confusion_matrix[:session_class, :session_class] # extract a first 65*65 submatrix from a 100*100 matrix
        # np.diag(confusion_matrix) / np.sum(confusion_matrix, axis=1): accuracy of each class
        # np.sum(np.diag(confusion_matrix)) / np.sum(confusion_matrix): overall accuracy
        return torch.diag(confusion_matrix) / torch.sum(confusion_matrix, dim=1), torch.sum(torch.diag(confusion_matrix)) / torch.sum(confusion_matrix)

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)

        # to place the correct predictions for each class on a diagonal in the confusion matrix
        label = self.num_class * gt_image[mask].int() + pre_image[mask]

        # each element in count represents the number of its index appears in the label
        count = torch.bincount(label, minlength=self.num_class ** 2)

        # the number of class n is predicted as class m is in the position of confusion_matrix[n][m]
        confusion_matrix = count.view(self.num_class, self.num_class)

        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = torch.zeros((self.num_class,) * 2).to(self.device)

from torchvision import models
from utils.model.my_model import my_model
from utils.model.backbone.resnet18_no1 import resnet18_cbam1, resnet18_cbam1_512


my_models = {
    'my': my_model,
}

backbones = {
    'resnet18': models.resnet18,
    'resnet18_no1': resnet18_cbam1,
    'resnet18_no1_512': resnet18_cbam1_512,
}


def prepare_model(args):
    if args.model_name: # args.model_name='my'
        # args.backbone_name='resnet18_no1', args.pretrained=False
        model = my_models[args.model_name](backbone=backbones[args.backbone_name], pretrained=args.pretrained, args=args)
    else:
        model = None
    return model

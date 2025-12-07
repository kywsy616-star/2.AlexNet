import torch
from torch import nn
from torchsummary import summary
import torch.nn.functional as F


class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        self.ReLU = nn.ReLU()
        self.c1 = nn.Conv2d(in_channels=1, out_channels=96, kernel_size=11, stride=4)    # PPT中的流程图的输入层是没有的是  # 输出通道数=卷积核的个数
        self.s2 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.c3 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2)  # stride=1 默认值
        self.s4 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.c5 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1)
        self.c6 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1)
        self.c7 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1)
        self.s8 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.flatten = nn.Flatten()
        self.f1 = nn.Linear(6*6*256, 4096)  # 不同框架全连接层的叫法不同，相当于keras中的Dence
        self.f2 = nn.Linear(4096, 4096)
        self.f3 = nn.Linear(4096, 10)

        for m in self.modules():  # 逻辑上先处理卷积层参数，再处理全连接层参数
            # print(m)  # 打印出每一层
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # w参数 - kaiming初始化
                if m.bias is not None:  # 如果卷积层存在bias
                    nn.init.constant_(m.bias, 0)  # b参数 - 值设为0
            elif isinstance(m, nn.Linear):   # elif是互斥分支，本代码使用elif可以节省一次判断
                nn.init.normal_(m.weight, 0, 0.01)  # 正态分布的两个值，一个均值，一个方差
                if m.bias is not None:  # 如果卷积层存在bias
                    nn.init.constant_(m.bias, 0)  # b参数 - 值设为0

    def forward(self, x):
        x = self.ReLU(self.c1(x))  # 卷积经过每一层需要ReLU激活函数
        x = self.s2(x)
        x = self.ReLU(self.c3(x))
        x = self.s4(x)
        x = self.ReLU(self.c5(x))
        x = self.ReLU(self.c6(x))
        x = self.ReLU(self.c7(x))
        x = self.s8(x)

        x = self.flatten(x)
        x = self.ReLU(self.f1(x))
        x = F.dropout(x, 0.5)  # 有50%的失活
        x = self.ReLU(self.f2(x))
        x = F.dropout(x, 0.5)  # 有50%的失活
        x = self.f3(x)
        return x  # 把最终的结果交回去，后面可以接loss函数或者softmax分类


if __name__ == '__main__':
    # 设定训练用到的设备，有GPU用GPU，没有就是CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    model = AlexNet().to(device)  # model:变量名，起个外号叫model ； 把AlexNet放入到device里面
    print(summary(model, (1, 227, 227)))



import torch
import torch.utils.data as Data  # torch中数据集处理的库
from torchvision import transforms  # transforms变形工具箱，数据集处理
from torchvision.datasets import FashionMNIST  # torchvision是torch官方的视觉工具箱； .dataset是专门放线程图片数据集；FashionMNIST衣服鞋子图片合集
from model import AlexNet
import time


# 数据加载函数，导入测试数据
def test_data_process():
    test_data = FashionMNIST(root="./data",  # 数据集下载的根目录
                              train=False,  # 只需要测试集的10000张图片   在这个FashionMNIST包里已经封装好了
                              transform=transforms.Compose([transforms.Resize(size=227), transforms.ToTensor()]),  # 在AlexNet中size224 / 227# 尺寸和格式转换，神经网络要跑的格式tensor格式
                              download=True
                              )

    test_dataloader = Data.DataLoader(dataset=test_data,
                                       batch_size=1,  # 测试的数据我们希望他是一张一张去测试，所以一张一批次
                                       shuffle=True,
                                       num_workers=0)  # 启用4个子进程并行加载数据，可以依据训练的机器修改

    return test_dataloader
# test_dataloader = test_data_process()   # 这一行可以当做一个小测试，测试代码是否有问题



# 测试函数
def test_model_process(model, test_dataloader):
    # 设定测试用到的设备，有GPU用GPU，没有就是CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(device)

    model = model.to(device)  # 将模型放入训练设备当中

    # 记录测试的时间
    since = time.time()

    # 初始化参数
    test_corrects = 0.0
    test_num = 0



    with torch.no_grad():  # 只进行前线传播，不进行参数计算。with是Python 上下文管理器关键字，用于进入运行时上下文，保证块内代码执行完毕后自动执行清理（退出）操作   torch.no_grad() 梯度关闭计算器（置0）：在测试过程中的前线传播节省显存、加速计算，确保不会误触梯度积累操作，常用于验证、测试或模型参数更新阶段
        for test_data_x, test_data_y in test_dataloader:  # 从test_dataloader这里获取的数据就是每次批次的数据
            test_data_x = test_data_x.to(device)  # 将特征放入设备中
            test_data_y = test_data_y.to(device)  # 将标签放入设备中

            model.eval()  # 设置为测试模式
            output = model(test_data_x)  # 前向传播过程，输入为测试数据集，输出为每个样本的预测值
            pre_lab = torch.argmax(output, dim=1)  # dim=1 表示“在这一行内方向找最大值”    dim=1 让 argmax 沿着列索引扫描，返回每行里得分最高的那列下标
            test_corrects += torch.sum(pre_lab == test_data_y.data)  # 预测正确，则准确度+1 。torch.sum布尔张量求和   .data把这个张量标签的数值拿出来
            test_num += test_data_x.size(0)  # 将所有的测试样本累加

    test_acc = test_corrects.double().item() / test_num  # 计算准确率
    print("测试的准确率为：", test_acc)
    time_use = time.time() - since
    print("测试耗费的时间{:0f}m{:0f}s".format(time_use // 60, time_use % 60))


# 上述测试数据已经处理完毕
# 下面开始测试
if __name__ == '__main__':
    model = AlexNet()  # 加载模型
    model.load_state_dict(torch.load("best model.pth"))  # 加载实例化模型

    test_dataloader = test_data_process()  # 加载测试数据
    # test_model_process(model, test_dataloader)  # 加载模型测试函数

    # # 设定测试用到的设备，有GPU用GPU，没有就是CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # # print(device)
    #                                                          #  总共十个类别，对应这0到9，模型输出的是对应十个类别的衣服概率值，取最大概率的那个，就等于模型预测到属于这个衣服  ??
    model = model.to(device)
    classes = ['T恤/上衣', '裤子', '套头衫', '连衣裙', '外套', '凉鞋', '衬衫', '运动鞋', '包', '短靴']  # 预测列表
    with torch.no_grad():
        for b_x, b_y in test_dataloader:
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            model.eval()  # 设置模型为验证模式
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)  # dim=1 表示“在这一行内方向找最大值”    dim=1 让 argmax 沿着列索引扫描，返回每行里得分最高的那列下标
            result = pre_lab.item()  # .item()获取张量内的数值
            label = b_y.item()

            print("预测值：", classes[result],  "真实值：", classes[label])

































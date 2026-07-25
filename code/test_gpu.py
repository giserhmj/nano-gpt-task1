import torch

# 1. 检测基础CUDA状态
print("torch cuda可用：", torch.cuda.is_available())
print("cuda版本：", torch.version.cuda)
print("GPU数量：", torch.cuda.device_count())
if torch.cuda.is_available():
    print("GPU名称：", torch.cuda.get_device_name(0))

# 2. 测试张量能否放到GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
test_tensor = torch.randn(32, 128).to(device)
print("张量所在设备：", test_tensor.device)
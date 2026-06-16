import torch

print(torch.cuda.is_available())

if torch.cuda.is_available():
    device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    print(f'คุณใช้ GPU : {device_name}')
else:
    print('Cuda is not avaliable . Using cpu')    
    
    
import torch
print(torch.__version__)  # ตรวจสอบเวอร์ชันของ PyTorch
print(torch.cuda.is_available())  # ตรวจสอบว่า CUDA ใช้งานได้หรือไม่
print(torch.version.cuda)  # ตรวจสอบเวอร์ชันของ CUDA ที่ PyTorch ใช้
print(torch.cuda.get_device_name(0))  # แสดงชื่อ GPU ที่ใช้
    
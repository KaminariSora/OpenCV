import torch

print(torch.cuda.is_available())

if torch.cuda.is_available():
    device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    print(f'Device name: {device_name}')
else:
    print('cuda is not avaliable.')
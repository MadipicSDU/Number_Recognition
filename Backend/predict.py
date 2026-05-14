import torch
import torch.nn.functional as F
from torch import nn
from torchvision import transforms



def predict(img):
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Resize((28, 28)),
                                    transforms.Normalize((0.1307,), (0.3081,))])
    imgtensor = transform(img)
    imgtensor = imgtensor.unsqueeze(0)
    imgtensor = imgtensor.to(torch.device("cpu"))

    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)

            self.pool = nn.MaxPool2d(2, 2)

            self.linear1 = nn.Linear(in_features=7 * 7 * 64, out_features=128)
            self.linear2 = nn.Linear(in_features=128, out_features=10)

        def forward(self, x):
            # conv1: 1 → 32 channels, 28×28
            x = self.pool(F.relu(self.conv1(x)))  # → 32 channels, 14×14
            # conv2: 32 → 64 channels, 14×14
            x = self.pool(F.relu(self.conv2(x)))  # → 64 channels, 7×7
            # flatten
            x = x.view(x.size(0), -1)  # 64*7*7 = 3136
            x = F.relu(self.linear1(x))
            x = self.linear2(x)
            x = F.softmax(x, dim=1)
            return x

    model = Net()  # create model instance

    state_dict = torch.load('model.pth', map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)

    model.eval()  # very important for inference
    output = model(imgtensor)

    return output
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import transforms, datasets

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Resize((28,28)),
                                transforms.Normalize((0.1307,), (0.3081,))])

training_set = datasets.MNIST(root='./data', train=True, transform=transform)

test_set = datasets.MNIST(root='./data', train=False, transform=transform)

train_loader = torch.utils.data.DataLoader(training_set, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=64, shuffle=True)

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)


        self.linear1 = nn.Linear(in_features=7*7*64, out_features=128)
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
        return x

model = Net().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(3):
    running_loss = 0.0
    for i, data in enumerate(train_loader, 0):
        inputs, labels = data
        inputs, labels = inputs.to(device), labels.to(device)  # <--- move to GPU

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if i % 100 == 99:
            print('[%d, %5d] loss: %.3f' % (epoch + 1, i + 1, running_loss / 100))
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")
torch.save(model.state_dict(), "Backend/model.pth")


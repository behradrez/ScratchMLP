import tqdm
from torchvision.models import resnet18, ResNet18_Weights
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

class pretrained_cnn(nn.Module):
    def __init__(self, num_layers, hidden_dim):
        super().__init__()

        pretrained = resnet18(weights=ResNet18_Weights.DEFAULT)
        for param in pretrained.parameters():
            param.requires_grad = False

        pretrained.fc = n_layer_fc(num_layers, hidden_dim, pretrained.inplanes, 10)
        self.layers = pretrained

        self.train_accuracies = []
        self.train_losses = []
        self.test_accuracies = []
        self.test_losses = []

    def forward(self, x):
        x = self.layers(x)
        return x

class n_layer_fc(nn.Module):
    def __init__(self, layers, hidden_dim, input_dim, num_classes):
        super().__init__()

        self.activation = nn.ReLU()
        self.fc_layers = nn.ModuleList([
            nn.Linear(in_features=(input_dim if i==0 else hidden_dim), out_features=(num_classes if i==layers-1 else hidden_dim)) for i in range(layers)
        ])

    def forward(self, x):
        for i in range(len(self.fc_layers)):
            if i != len(self.fc_layers) - 1:
                x = self.activation(self.fc_layers[i](x))
            else:
                x = self.fc_layers[i](x)
        
        return x

def fine_tune_pretrained(train_data, test_data, num_layers=3, hidden_dim=128, num_epochs=2, learning_rate=1e-3, batch_size=16, verbose=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = pretrained_cnn(num_layers, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct_pred = 0
        total_pred = 0
        for images, labels in tqdm.tqdm(train_loader, leave=verbose):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)
            loss = loss_fn(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct_pred += (predictions == labels).sum().item()
            total_pred += len(predictions)

        model.train_accuracies.append(correct_pred/total_pred)
        model.train_losses.append(total_loss)
        if verbose:
            print(f'Loss at epoch {epoch + 1}: {total_loss:.4f}, Accuracy: {correct_pred/total_pred:.2%}')
        if test_data:
            l, a = evaluate_model(model, test_loader, batch_size, loss_fn, verbose, device)
            model.test_accuracies.append(a)
            model.test_losses.append(l)

    if verbose:
        print('\nFinished Training CNN model')
    return model


def evaluate_model(model, loader, batch_size, loss_fn, verbose, device):
    model.eval()

    total_loss = 0
    correct_pred = 0
    total_pred = 0

    for images, labels in tqdm.tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)
        loss = loss_fn(outputs, labels)
        total_loss += loss.item()
        correct_pred += (predictions == labels).sum().item()
        total_pred += len(predictions)

    accuracy = correct_pred/total_pred

    if verbose:
        print(f'Test loss: {total_loss:.4f}, Accuracy: {accuracy:.2%}')
    
    return total_loss, accuracy
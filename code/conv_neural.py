import tqdm
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

class CNN(nn.Module):
    def __init__(self, input_size=28, num_classes=10, image_dim=1, num_filters_list=[32,64], kernel_sizes=[3,3], pool_kernel=2, in_features=256, dropout=0.25, activation='relu'):
        super(CNN, self).__init__()

        assert len(num_filters_list) == len(kernel_sizes)
        self.test_accuracies = []
        self.test_losses = []
        self.train_accuracies = []
        self.train_losses = []

        self.image_dim = image_dim

        self.dropout = nn.Dropout(dropout)

        in_dim_list = [image_dim] + num_filters_list#default=[1,32,64]

        self.filter_list = nn.ModuleList([
            nn.Conv2d(in_channels=in_dim_list[i],#last element is never accessed
                      out_channels=num_filters_list[i],
                      kernel_size=kernel_sizes[i],
                      padding=1
                      )#default=[(in:1,out:32,kernel:3), (in:32,out:64,kernel:3)]
                      #default stride is kernel size
            for i in range(len(num_filters_list))
        ])

        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'softplus':
            self.activation = nn.Softplus()
        else:
            raise ValueError(f'{activation} is not an accepted activation function')

        self.final_out_size = input_size
        for i in range(len(num_filters_list)):
            self.final_out_size = math.floor(self.final_out_size / pool_kernel)

        self.final_out_size = self.final_out_size ** 2 * num_filters_list[-1]

        self.fully_connected_hidden = nn.Linear(self.final_out_size, in_features)#always 2 ff layers at the end, one with dropout, one fully connected (can change this to be a ModuleList later)
        self.fully_connected_out = nn.Linear(in_features, num_classes)
        self.pool = nn.MaxPool2d(pool_kernel)

    def forward(self, x):
        for conv_layer in self.filter_list:
            x = self.pool(self.activation(conv_layer(x)))

        x = x.view(-1, self.final_out_size)
        x = self.activation(self.fully_connected_hidden(x))
        x = self.dropout(x)
        x = self.fully_connected_out(x)
        return x

def train_cnn_full(
        train_data,
        test_data=None,
        batch_size=16,
        learning_rate=1e-3,
        num_epochs=2,
        input_size=28,
        num_classes=10,
        image_dim=1,
        num_filters_list=[32,64],
        kernel_sizes=[3,3],
        pool_kernel=2,
        in_features=256,
        dropout=0.25,
        activation='relu',
        verbose=True
        ):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = CNN(
        input_size=input_size,
        num_classes=num_classes,
        image_dim=image_dim,
        num_filters_list=num_filters_list,
        kernel_sizes=kernel_sizes,
        pool_kernel=pool_kernel,
        in_features=in_features,
        dropout=dropout,
        activation=activation
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    loader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct_pred = 0
        total_pred = 0
        for images, labels in tqdm.tqdm(loader, leave=verbose):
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
            l, a = evaluate_model(model, test_data, batch_size, loss_fn, verbose, device)
            model.test_accuracies.append(a)
            model.test_losses.append(l)

    if verbose:
        print('\nFinished Training CNN model')
    return model

def evaluate_model(model, test_dataset, batch_size, loss_fn, verbose, device):
    model.eval()
    loader = DataLoader(test_dataset, batch_size=batch_size)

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
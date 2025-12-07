from typing import Type
import numpy as np
from abc import ABC, abstractmethod
class Layers:
    class ActivationLayer(ABC):
        @abstractmethod
        def forward(self, x:np.ndarray):
            pass

        @abstractmethod
        def backward(self, dLoss_doutput:np.ndarray):
            pass
    class LossLayer(ABC):
        @abstractmethod
        def forward(self, y_pred:np.ndarray, y_true:np.ndarray) -> np.ndarray:
            """Returns loss from prediction and ground truth based on specific loss function"""
            pass

        @abstractmethod
        def backward(self):
            pass

    class Flatten:
        def forward(self, x:np.ndarray):
            self.input_shape = x.shape
            return x.reshape(x.shape[0], -1)
        
        def backward(self, dLoss_doutput:np.ndarray):
            """returns dL_dX"""
            return dLoss_doutput.reshape(self.input_shape)

    class Linear:
        def __init__(self, num_outputs, initializer_type=None, regularization_mode="None", regularization_factor=0.01):
            self.num_outputs = num_outputs
            self.w = None
            self.b = None
            self.initializer_type = initializer_type
            self.regularization_mode = regularization_mode
            self.regularization_factor = regularization_factor

        def forward(self, x):
            if self.w is None:
                if self.initializer_type is None:
                    self.w = np.random.randn(x.shape[1], self.num_outputs) * 0.01
                    self.b = np.zeros((self.num_outputs,))
                elif self.initializer_type == 'xavier':
                    limit = np.sqrt(6 / (x.shape[1] + self.num_outputs))
                    self.w = np.random.uniform(-limit, limit, (x.shape[1], self.num_outputs))
                    self.b = np.zeros((self.num_outputs,))
            self.x = x
            return x @ self.w + self.b
        
        def backward(self, dLoss_doutput):
            """returns dL_dW, dL_dX"""
            dL_dW = self.x.T @ dLoss_doutput
            dL_dX = dLoss_doutput @ self.w.T
            dL_dB = np.sum(dLoss_doutput,axis=0)
            
            if self.regularization_mode == "L2":
                dL_dW += self.regularization_factor * self.w
            elif self.regularization_mode == "L1":
                dL_dW += self.regularization_factor * np.sign(self.w)
            
            return dL_dW, dL_dX, dL_dB
    
    class Relu(ActivationLayer):
        def forward(self, x):
            self.mask = x > 0
            return x * self.mask
        
        def backward(self, dLoss_doutput):
            """returns dL_dX"""
            dL_dX = dLoss_doutput * self.mask
            return dL_dX
        
    class LeakyRelu(ActivationLayer):
        def __init__(self, alpha=0.01):
            self.alpha = alpha

        def forward(self, x:np.ndarray):
            self.x = x
            out = np.where(x > 0, x, self.alpha * x)
            return out

        def backward(self, dLoss_doutput:np.ndarray):
            """returns dL_dX"""
            dL_dX = dLoss_doutput * np.where(self.x > 0, 1, self.alpha)
            return dL_dX
        
    class Sigmoid(ActivationLayer):
        def forward(self, x:np.ndarray):
            out = 1 / (1 + np.exp(-x))
            self.out = out
            return out

        def backward(self, dLoss_doutput:np.ndarray):
            """returns dL_dX"""
            dL_dX = dLoss_doutput * self.out * (1 - self.out)
            return dL_dX

    class Tanh(ActivationLayer):
        def forward(self, x:np.ndarray):
            out = np.tanh(x)
            self.out = out
            return out
        def backward(self, dL_doutput):
            """returns dL_dX"""
            # formula: d(tanH) = 1 - tanh^2
            dL_dX = dL_doutput * (1 - np.pow(self.out,2))
            return dL_dX
    
    class Softmax(ActivationLayer):
        def forward(self, x:np.ndarray):
            x_ = x - np.max(x, axis=-1, keepdims=True) # numerical stability
            exp = np.exp(x_)
            self.out = exp / np.sum(exp, axis=-1, keepdims=True)
            return self.out

        def backward(self, dL_dy):
            """returns dL_dX"""
            dot = np.sum(dL_dy * self.out, axis=-1, keepdims=True)
            dL_dX = self.out * (dL_dy - dot)
            return dL_dX
        
    class CrossEntropy(LossLayer):
        def forward(self, y_pred, y_true):
            eps = 1e-15
            self.y_pred = y_pred
            self.y_true = y_true

            log_probs = np.log(y_pred + eps)
            loss = -np.sum(y_true * log_probs) / y_pred.shape[0]
            return loss
        
        def backward(self):
            eps = 1e-15
            B = self.y_pred.shape[0]
            return -(self.y_true / (self.y_pred + eps)) / B
        

class ModelConfig:
    def __init__(self, batch_size=64, learning_rate=0.01, num_epochs=10000, regularization_factor=0.01, regularization_mode="None", initializer_type=None):
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.regularization_factor = regularization_factor
        self.regularization_mode = regularization_mode
        self.initializer_type = initializer_type

class MLP:
    def __init__(
            self,
            layers: list[tuple[Layers, int | None]], # Expects (LayerClass, OutputSize) , OutputSize required for Linear only
            loss_function: Type[Layers.LossLayer] = Layers.CrossEntropy,
            config: ModelConfig | None = None
            ):
        self.layers = []
        self.config = config or ModelConfig()
        self.loss_function : Layers.LossLayer = loss_function()
        
        self.training_losses = []
        self.validation_losses = []
        self.test_losses = []
        
        self.validation_accuracies = []
        self.test_accuracies = []

        for layer, init_arg in layers:
            if layer is Layers.Linear:
                self.layers.append(
                    Layers.Linear(
                        init_arg, 
                        regularization_mode=self.config.regularization_mode, 
                        regularization_factor=self.config.regularization_factor,
                        initializer_type=self.config.initializer_type
                        )
                    )
            elif init_arg is not None:
                self.layers.append(layer(init_arg))
            else: self.layers.append(layer())

    def _forward(self,x, y):
        self.layer_outputs = [x]
        
        for layer in self.layers:
            self.layer_outputs.append(layer.forward(self.layer_outputs[-1]))
        
        pred = self.layer_outputs[-1]
        loss = self.loss_function.forward(pred, y) if y is not None else None

        return pred, loss

    def fit(self, dataloader, val_dataloader, test_dataloader):
        best_val_loss = float('inf')
        num_no_improve_epochs = 0
        threshold_no_improve = 40
        for epoch in range(self.config.num_epochs):
            train_loss = 0
            for x_batch, y_batch in dataloader:
                x, y = self._convert_to_numpy((x_batch, y_batch))
                pred, loss = self._forward(x, y)
                train_loss += loss

                grad = self.loss_function.backward()
                for layer in reversed(self.layers):
                    if isinstance(layer, Layers.Linear):
                        dL_dW, dL_dX, dL_dB = layer.backward(grad)
                        layer.w -= self.config.learning_rate * dL_dW
                        layer.b -= self.config.learning_rate * dL_dB
                        grad = dL_dX
                    else:
                        grad = layer.backward(grad)
            
            avg_epoch_loss = train_loss / len(dataloader)
            self.training_losses.append(avg_epoch_loss)

            # Validation check loop, same as .no_grad()
            val_loss = 0
            correct = 0
            total = 0
            for x_val_batch, y_val_batch in val_dataloader:
                x_val, y_val = self._convert_to_numpy((x_val_batch, y_val_batch))
                pred, loss = self._forward(x_val, y_val)
                val_loss += loss
                correct += np.sum(np.argmax(pred, axis=1) == np.argmax(y_val, axis=1))
                total += y_val.shape[0]

            val_accuracy = correct / total
            self.validation_accuracies.append(val_accuracy)

            avg_val_loss = val_loss / len(val_dataloader)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                num_no_improve_epochs = 0
            else:
                num_no_improve_epochs += 1
            self.validation_losses.append(avg_val_loss)
            
            # Test set evaluation
            test_loss = 0
            correct = 0
            total = 0
            for x_test_batch, y_test_batch in test_dataloader:
                x_test, y_test = self._convert_to_numpy((x_test_batch, y_test_batch))
                pred, loss = self._forward(x_test, y_test)
                test_loss += loss
                correct += np.sum(np.argmax(pred, axis=1) == np.argmax(y_test, axis=1))
                total += y_test.shape[0]
            
            avg_test_loss = test_loss / len(test_dataloader)
            self.test_losses.append(avg_test_loss)
            
            test_accuracy = correct / total
            self.test_accuracies.append(test_accuracy)

            # Early stopping condition
            if num_no_improve_epochs >= threshold_no_improve:
                print(f'Early stopping at epoch {epoch+1} with validation loss {avg_val_loss}')
                break
            if epoch == 0 or (epoch+1) % 25 == 0:
                print(f"""Epoch {epoch+1}: Training Loss: {avg_epoch_loss}, Validation Loss: {avg_val_loss}, Validation Accuracy: {val_accuracy}, Test Loss: {avg_test_loss}, Test Accuracy: {test_accuracy}""")

    def predict(self, x:np.ndarray):
        pred, _ = self._forward(x, y=None)
        return pred

    def _convert_to_numpy(self, batch, num_classes=10):
        """Takes a batch of data (image, label).
        Converts tensor to numpy array, and label from integer to one-hot encoding numpy array"""
        images, labels = batch
        images_np = images.numpy()
        labels_one_hot = np.zeros((labels.size(0), num_classes))
        for idx, label in enumerate(labels):
            labels_one_hot[idx, label] = 1
        return images_np, labels_one_hot

    def _split_to_batches(self, x_data, y_data):
        num_batches = len(x_data) / self.config.batch_size
        return [(
            x_data[self.config.batch_size*i:self.config.batch_size*(i+1)],
            y_data[self.config.batch_size*i:self.config.batch_size*(i+1)],
            ) for i in range(num_batches)]
        
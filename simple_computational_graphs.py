import torch
from torch import nn

# scalar example
class NN_scalar(nn.Module):
    def __init__(self):
        super(NN_scalar, self).__init__()

    def forward(self, x):
        alpha = 5
        z = alpha*x
        return z


model_scalar = NN_scalar()
dummy_input = torch.tensor([1])
    
# You can use Netron to visualize these onnx models 
torch.onnx.export(
    model_scalar,
    dummy_input,
    "model_scalar.onnx",
    export_params=True,        # store trained weights
    opset_version=13,          # safe default
    input_names=["input"],
    output_names=["output"]
)



# multi-input example
class NN_multi(nn.Module):
    def __init__(self, W, b):
        super(NN_multi, self).__init__()
        self.W = W
        self.b = b

    def forward(self, x):
        z = torch.relu(self.W@x + self.b)
        return z

W = torch.rand((8, 10))
b = torch.rand((8,1))
model_multi = NN_multi(W, b)
dummy_input = torch.ones((10, 1))
    
# You can use Netron to visualize these onnx models 
torch.onnx.export(
    model_multi,
    dummy_input,
    "model_multi.onnx",
    export_params=True,        # store trained weights
    opset_version=13,          # safe default
    input_names=["input"],
    output_names=["output"]
)
        
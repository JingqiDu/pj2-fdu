import matplotlib as mpl  
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm
from models.vgg import VGG_A_BN
from models.vgg import VGG_A
from models.vgg import VGG_A_Dropout
from models.vgg import VGG_A_Dropout_BN
from models.vgg import VGG_A_Light
from models.vgg import VGG_A_Light_BN
from torchvision import datasets, transforms

# 基础参数与模型配置
num_workers = 4
batch_size   = 128
base_dir     = '/mnt/disk2/jiexiang.lan/Blue/PJ2_codes-DL&NN/VGG_BatchNorm'
figures_path = os.path.join(base_dir, 'reports', 'figures')
models_path  = os.path.join(base_dir, 'reports', 'models')
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)
device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 数据预处理与加载
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])
train_dataset = datasets.CIFAR10(root=os.path.join(base_dir,'data'),
                                 train=True, download=False,
                                 transform=transform)
val_dataset   = datasets.CIFAR10(root=os.path.join(base_dir,'data'),
                                 train=False, download=False,
                                 transform=transform)
train_loader  = torch.utils.data.DataLoader(train_dataset,
                                            batch_size=batch_size,
                                            shuffle=True,
                                            num_workers=num_workers)
val_loader    = torch.utils.data.DataLoader(val_dataset,
                                            batch_size=batch_size,
                                            shuffle=False,
                                            num_workers=num_workers)

# 计算分类准确率
def get_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            preds = model(X).argmax(dim=1)
            correct += (preds == y).sum().item()
            total   += y.size(0)
    return correct / total

# 设置随机种子，保证可复现
def set_random_seeds(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False

# 训练函数
def train(model, optimizer, criterion, train_loader, val_loader,
          scheduler=None, epochs_n=100, best_model_path=None):
    model.to(device)
    losses_list = []
    for epoch in tqdm(range(epochs_n), unit='epoch', desc='Training'):
        if scheduler:
            scheduler.step()
        model.train()
        running_loss = 0.0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            running_loss += loss.item()
            loss.backward()
            optimizer.step()

        avg_loss = running_loss / len(train_loader)
        losses_list.append(avg_loss)

        val_acc = get_accuracy(model, val_loader)
        if best_model_path and val_acc > getattr(train, 'best_val_acc', 0):
            torch.save(model.state_dict(), best_model_path)
            train.best_val_acc = val_acc
    return losses_list

def train_curves(ModelClass, label):
    all_losses = []
    for lr in learning_rates:
        print(f"\nTraining {label} with learning rate {lr}")
        model = ModelClass().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        best_model_path = os.path.join(models_path, f'{label}_lr_{lr:.0e}_best.pth')
        losses = train(model, optimizer, criterion,
                       train_loader, val_loader,
                       epochs_n=20,
                       best_model_path=best_model_path)
        loss_save_path = os.path.join(models_path, f'{label}_loss_lr_{lr:.0e}.txt')
        np.savetxt(loss_save_path, losses, fmt='%.6f')
        all_losses.append(losses)
    losses_array = np.array(all_losses)
    max_curve = losses_array.max(axis=0)
    min_curve = losses_array.min(axis=0)
    return max_curve, min_curve


#可视化loss landscape部分代码
'''
if __name__ == '__main__':
    set_random_seeds(2020)
    #model = VGG_A_BN()
    model = VGG_A()
    lr = 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_model_path = os.path.join(models_path, 'vgg_a_best.pth')

    # 训练并记录 Loss
    losses = train(model, optimizer, criterion,
                   train_loader, val_loader,
                   epochs_n=20,
                   best_model_path=best_model_path)

    # 绘制 Loss vs Epoch
    np.savetxt(os.path.join(models_path, 'loss.txt'), losses, fmt='%.6f')
    plt.figure()
    plt.plot(losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss over Epochs')
    plt.legend()
    plt.savefig(os.path.join(figures_path, 'loss_curve.png'))
    plt.close()

    # Loss Landscape 可视化
    theta0 = torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu()
    dim = theta0.numel()
    alphas = np.linspace(-1.0, 1.0, 41)
    betas  = np.linspace(-1.0, 1.0, 41)
    A, B   = np.meshgrid(alphas, betas)
    fig = plt.figure(figsize=(12,10))
    axes = [fig.add_subplot(2,2,i+1, projection='3d') for i in range(4)]
    model.eval()
    X0, y0 = next(iter(train_loader))
    X0, y0 = X0.to(device), y0.to(device)
    for k in tqdm(range(4), desc='Plotting Loss Landscapes'):
        
        # 随机选择四组正交参数方向 δ_k, η_k
        delta = torch.randn(dim)
        delta /= delta.norm()
        eta   = torch.randn(dim)
        eta  -= torch.dot(eta, delta) * delta
        eta  /= eta.norm()

        # 计算 loss_grid
        loss_grid = np.zeros_like(A, dtype=float)
        with torch.no_grad():
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    theta = theta0 + A[i,j]*delta + B[i,j]*eta
                    torch.nn.utils.vector_to_parameters(theta.to(device), model.parameters())
                    loss_grid[i,j] = criterion(model(X0), y0).item()

        # 绘制子图
        ax = axes[k]
        ax.plot_surface(A, B, loss_grid,
                        rstride=1, cstride=1,
                        cmap='viridis', edgecolor='none')
        ax.set_title(f'Direction Pair {k+1}')
        ax.set_xlabel('α')
        ax.set_ylabel('β')
        ax.set_zlabel('Loss')

    # 恢复原参数
    torch.nn.utils.vector_to_parameters(theta0.to(device), model.parameters())

    plt.tight_layout()
    fig_path = os.path.join(figures_path, 'loss_landscape.png')
    plt.savefig(fig_path)
    plt.close(fig)

    print(f"Saved 2x2 Loss Landscape Grid to: {fig_path}")'''


#BN稳定性探索部分代码
if __name__ == '__main__':
    set_random_seeds(2020)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    learning_rates = [1e-4, 1e-3, 3e-3, 5e-4]
    plt.figure(figsize=(18, 5))

    def plot_loss_subplot(idx, model1, model2, name1, name2, title):
        max1, min1 = train_curves(model1, name1)
        max2, min2 = train_curves(model2, name2)
        epochs = np.arange(len(max1))
        ax = plt.subplot(1, 3, idx)
        ax.fill_between(epochs, min1, max1, color='red', alpha=0.3, label=f'{name1} Range')
        ax.fill_between(epochs, min2, max2, color='blue', alpha=0.3, label=f'{name2} Range')
        ax.plot(max1, color='red', linestyle='--', label=f'{name1} Max')
        ax.plot(min1, color='red', label=f'{name1} Min')
        ax.plot(max2, color='blue', linestyle='--', label=f'{name2} Max')
        ax.plot(min2, color='blue', label=f'{name2} Min')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()

    plot_loss_subplot(1, VGG_A, VGG_A_BN, 'VGG_A', 'VGG_A_BN', 'VGG_A vs VGG_A_BN')
    plot_loss_subplot(2, VGG_A_Dropout, VGG_A_Dropout_BN, 'VGG_A_Dropout', 'VGG_A_Dropout_BN', 'VGG_Dropout vs VGG_Dropout+BN')
    plot_loss_subplot(3, VGG_A_Light, VGG_A_Light_BN, 'VGG_A_Light', 'VGG_A_Light_BN', 'VGG_Light vs VGG_Light+BN')

    plt.tight_layout()
    save_path = os.path.join(figures_path, 'loss_range_comparison.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved comparison plot to: {save_path}")

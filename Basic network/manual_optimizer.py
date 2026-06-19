import os
import pickle
import time
import numpy as np
import torch
import matplotlib.pyplot as plt


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(BASE_DIR, 'VGG_BatchNorm', 'data', 'cifar-10-batches-py')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULT_DIR, exist_ok=True)


def load_cifar10_subset(train_limit=2048, test_limit=512):
    train_data, train_labels = [], []
    with open(os.path.join(DATA_DIR, 'data_batch_1'), 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    train_data.append(batch[b'data'][:train_limit])
    train_labels.extend(batch[b'labels'][:train_limit])

    with open(os.path.join(DATA_DIR, 'test_batch'), 'rb') as f:
        test_batch = pickle.load(f, encoding='bytes')

    x_train = np.vstack(train_data).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_train = np.array(train_labels, dtype=np.int64)
    x_test = test_batch[b'data'][:test_limit].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_test = np.array(test_batch[b'labels'][:test_limit], dtype=np.int64)

    return torch.tensor(x_train), torch.tensor(y_train), torch.tensor(x_test), torch.tensor(y_test)


def manual_relu(x):
    return torch.maximum(x, torch.zeros_like(x))


def manual_conv2d(x, weight, bias, padding=1):
    if padding > 0:
        x = torch.nn.functional.pad(x, (padding, padding, padding, padding))
    n, c, h, w = x.shape
    out_c, _, kh, kw = weight.shape
    patches = x.unfold(2, kh, 1).unfold(3, kw, 1)
    patches = patches.contiguous().view(n, c, h - kh + 1, w - kw + 1, kh * kw)
    patches = patches.permute(0, 2, 3, 1, 4).contiguous().view(n, h - kh + 1, w - kw + 1, c * kh * kw)
    weight_flat = weight.view(out_c, c * kh * kw).t()
    out = torch.matmul(patches, weight_flat) + bias
    return out.permute(0, 3, 1, 2).contiguous()


def manual_max_pool2d(x, kernel_size=2):
    n, c, h, w = x.shape
    patches = x.unfold(2, kernel_size, kernel_size).unfold(3, kernel_size, kernel_size)
    return patches.contiguous().view(n, c, h // kernel_size, w // kernel_size, -1).max(dim=-1).values


def manual_linear(x, weight, bias):
    return torch.matmul(x, weight.t()) + bias


def manual_cross_entropy(logits, target):
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -log_probs[torch.arange(target.shape[0]), target].mean()


class ManualSGD:
    def __init__(self, params, lr=0.05):
        self.params = params
        self.lr = lr

    def zero_grad(self):
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()

    def step(self):
        with torch.no_grad():
            for param in self.params:
                param -= self.lr * param.grad


def forward(x, params):
    w_conv, b_conv, w_fc, b_fc = params
    x = manual_conv2d(x, w_conv, b_conv, padding=1)
    x = manual_relu(x)
    x = manual_max_pool2d(x, kernel_size=2)
    x = x.view(x.size(0), -1)
    return manual_linear(x, w_fc, b_fc)


def main():
    start = time.time()
    torch.manual_seed(2020)
    device = torch.device('cpu')

    x_train, y_train, x_test, y_test = load_cifar10_subset()
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_test, y_test = x_test.to(device), y_test.to(device)

    w_conv = (torch.randn(8, 3, 3, 3, device=device) * 0.05).requires_grad_()
    b_conv = torch.zeros(8, device=device, requires_grad=True)
    w_fc = (torch.randn(10, 8 * 16 * 16, device=device) * 0.01).requires_grad_()
    b_fc = torch.zeros(10, device=device, requires_grad=True)
    params = [w_conv, b_conv, w_fc, b_fc]

    optimizer = ManualSGD(params, lr=0.08)
    batch_size = 128
    epochs = 3
    losses = []

    for epoch in range(1, epochs + 1):
        order = torch.randperm(x_train.shape[0])
        epoch_loss = 0.0
        for start_idx in range(0, x_train.shape[0], batch_size):
            idx = order[start_idx:start_idx + batch_size]
            logits = forward(x_train[idx], params)
            loss = manual_cross_entropy(logits, y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * idx.shape[0]
        epoch_loss /= x_train.shape[0]
        losses.append(epoch_loss)
        print(f'Epoch {epoch}/{epochs} - Manual Optimizer Loss: {epoch_loss:.4f}')

    with torch.no_grad():
        preds = forward(x_test, params).argmax(dim=1)
        acc = (preds == y_test).float().mean().item()

    plt.figure()
    plt.plot(range(1, len(losses) + 1), losses, marker='o', label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Manual Optimizer Loss (Acc: {acc:.4f})')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    loss_path = os.path.join(RESULT_DIR, 'manual_optimizer_loss.png')
    plt.savefig(loss_path)
    plt.close()

    summary_path = os.path.join(RESULT_DIR, 'manual_optimizer_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f'epochs={epochs}\n')
        f.write(f'train_limit={x_train.shape[0]}\n')
        f.write(f'test_limit={x_test.shape[0]}\n')
        f.write(f'losses={losses}\n')
        f.write(f'accuracy={acc:.6f}\n')
        f.write(f'elapsed_seconds={time.time() - start:.2f}\n')

    print(f'Saved loss curve to: {loss_path}')
    print(f'Saved summary to: {summary_path}')
    print(f'Manual optimizer accuracy: {acc:.4f}')


if __name__ == '__main__':
    main()

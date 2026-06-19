import os
import importlib.util
import torch
import matplotlib.pyplot as plt


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RESULT_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULT_DIR, exist_ok=True)
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'best_model.pth')
TRAIN_PATH = os.path.join(os.path.dirname(__file__), 'train.py')


def load_train_module():
    spec = importlib.util.spec_from_file_location('pj2_train', TRAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    train_module = load_train_module()
    device = torch.device('cpu')
    model = train_module.CIFAR10Net().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    filters = model.layer1[0].weight.detach().cpu()
    filters = filters - filters.min(dim=1, keepdim=True).values.min(dim=2, keepdim=True).values.min(dim=3, keepdim=True).values
    filters = filters / (filters.max(dim=1, keepdim=True).values.max(dim=2, keepdim=True).values.max(dim=3, keepdim=True).values + 1e-8)

    cols = 8
    rows = (filters.shape[0] + cols - 1) // cols
    plt.figure(figsize=(cols * 1.4, rows * 1.4))
    for i in range(filters.shape[0]):
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(filters[i].permute(1, 2, 0).numpy())
        ax.axis('off')
        ax.set_title(f'F{i}', fontsize=8)
    plt.suptitle('First-layer Convolution Filters')
    plt.tight_layout()
    save_path = os.path.join(RESULT_DIR, 'filter_visualization.png')
    plt.savefig(save_path, dpi=200)
    plt.close()

    summary_path = os.path.join(RESULT_DIR, 'filter_visualization_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f'filter_shape={tuple(model.layer1[0].weight.shape)}\n')
        f.write(f'saved_path={save_path}\n')

    print(f'Saved filter visualization to: {save_path}')


if __name__ == '__main__':
    main()

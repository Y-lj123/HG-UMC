import argparse
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import SpectralClustering
from sklearn.metrics import pairwise_distances_argmin_min
from torch import nn, optim
from torch.utils.data import DataLoader
import dataloader
from model import HyperedgeGenerator, Network
from autoEncoder import ViewAutoEncoder
from metric import valid
import random

torch.set_printoptions(sci_mode=False, precision=4)


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description='Train Model')
    parser.add_argument('--dataset', default='handwritten', type=str)
    parser.add_argument('--batch_size', default=1024, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--autoEncoder_epochs', default=300, type=int)
    parser.add_argument('--learning_rate', default=0.003, type=float)
    parser.add_argument('--autoEncoder_learning_rate', default=0.001, type=float)
    parser.add_argument('--weight_decay', default=5e-4, type=float)
    parser.add_argument('--seed', default=64, type=int)
    parser.add_argument('--prototypes_per_class', default=4, type=int)
    parser.add_argument('--shared_embed_dim', default=16, type=int)
    parser.add_argument('--lambda_recon', default=1, type=float)
    parser.add_argument('--lambda_modeling', default=10, type=float)
    parser.add_argument('--lambda_fusion', default=300, type=float)
    return parser.parse_args()

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def train_autoencoder(autoEncoder, data_loader, optimizer, epochs, view, device):
    print('\n--- Training Auto-Encoder ---')
    recon_loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        autoEncoder.train()
        total_recon_loss = 0.0
        num_batches = 0

        for X, _, _ in data_loader:
            optimizer.zero_grad()
            X = [x.to(device) for x in X]
            _, reconstructions = autoEncoder(X)
            loss_recon = [recon_loss_fn(reconstructions[v], X[v]) for v in range(view)]
            loss = 10 * sum(loss_recon)
            loss.backward()
            optimizer.step()
            total_recon_loss += sum(loss_recon).item()
            num_batches += 1
        epoch_recon_loss = total_recon_loss / num_batches


def init_prototypes_with_spectral(init_Z, class_num, affiliation_map, device):
    spectral = SpectralClustering(
        n_clusters=class_num,
        affinity='nearest_neighbors',
        random_state=42
    )
    all_anchors = []
    all_prototypes = []
    for v in range(len(init_Z)):
        features_np = init_Z[v].cpu().detach().numpy()
        labels = spectral.fit_predict(features_np)
        centers_np = np.zeros((class_num, features_np.shape[1]))
        for c in range(class_num):
            cluster_points = features_np[labels == c]
            if len(cluster_points) > 0:
                centers_np[c] = cluster_points.mean(axis=0)
            else:
                centers_np[c] = features_np[np.random.choice(len(features_np))]

        closest_indices, _ = pairwise_distances_argmin_min(centers_np, features_np)
        anchors_np = features_np[closest_indices].astype(np.float32)
        anchors_v = torch.from_numpy(anchors_np).to(device)
        all_anchors.append(anchors_v)
        prototypes_v = anchors_v[affiliation_map]
        noise = torch.randn_like(prototypes_v) * 0.001
        prototypes_v = prototypes_v + noise
        all_prototypes.append(prototypes_v)

    all_anchors_stacked = torch.stack(all_anchors, dim=0).to(device)
    all_prototypes_stacked = torch.stack(all_prototypes, dim=0).to(device)
    return all_anchors_stacked, all_prototypes_stacked


def train_main_model(model, data_loader, optimizer, epochs, args, view, ref_view_idx, device):
    print('\n--- Start Training Model ---')
    recon_loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()

        epoch_loss = 0.0
        epoch_loss_modeling = 0.0
        epoch_loss_fusion = 0.0
        epoch_loss_recon = 0.0
        num_batches = 0

        for X, labels, _ in data_loader:
            optimizer.zero_grad()
            X = [x.to(device) for x in X]
            labels = [y.to(device).long() for y in labels]

            (_, _, loss_modeling, _, _, loss_fusion, _, reconstructions) = model(X, ref_view_idx)

            loss_recon = sum(recon_loss_fn(reconstructions[v], X[v]) for v in range(view))

            batch_loss = (args.lambda_fusion * loss_fusion +
                          args.lambda_modeling * loss_modeling +
                          args.lambda_recon * loss_recon)

            batch_loss.backward()
            optimizer.step()

            epoch_loss += batch_loss.item()
            epoch_loss_modeling += loss_modeling.item()
            epoch_loss_fusion += loss_fusion.item()
            epoch_loss_recon += loss_recon.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        avg_loss_modeling = epoch_loss_modeling / num_batches
        avg_loss_fusion = epoch_loss_fusion / num_batches
        avg_loss_recon = epoch_loss_recon / num_batches

        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}] | '
                f'Total Loss: {avg_loss:.4f} | ')

        if (epoch + 1) % args.epochs == 0:
            print(f'\n--- Validating model at Epoch {epoch + 1} ---')
            model.eval()
            valid(
                loader=data_loader,
                model=model,
                class_num=args.class_num,
                dataset_name=f'{args.dataset}_epoch{epoch + 1}',
                ref_view=ref_view_idx
            )
            model.train()
            print('=' * 75 + '\n')

    print('--- Training Finished ---')


def main():
    args = parse_args()
    setup_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        device = torch.device('cuda:2')
    print(f'Using device: {device}')

    dataset, dims, view, data_size, class_num = dataloader.load_data(args.dataset)
    args.class_num = class_num
    print(f"Dataset '{args.dataset}' loaded with {view} views. Dimensions: {dims}.")

    generator = torch.Generator().manual_seed(args.seed)
    data_loader = DataLoader(
        dataset,
        batch_size=data_size,
        shuffle=False,
        generator=generator,
        drop_last=True
    )
    print(f'DataLoader created')

    num_hyperedges = class_num * args.prototypes_per_class
    affiliation_map = torch.arange(num_hyperedges, device=device) // args.prototypes_per_class

    autoEncoder = ViewAutoEncoder(view_dims=dims, feature_dim=args.shared_embed_dim).to(device)
    optimizer_autoEncoder = optim.AdamW(
        autoEncoder.parameters(),
        lr=args.autoEncoder_learning_rate,
        weight_decay=args.weight_decay
    )

    ref_view_idx = int(np.argmax(dims))
    mode = 'train new model'
    #mode = 'load model'

    if mode == 'load model':
        print(f'Loading AutoEncoder weights from {args.dataset}_autoEncoder_weights.pth')
        autoEncoder.load_state_dict(
            torch.load(f'{args.dataset}_autoEncoder_weights.pth', map_location=device)
        )
    elif mode == 'train new model':
        train_autoencoder(
            autoEncoder=autoEncoder,
            data_loader=data_loader,
            optimizer=optimizer_autoEncoder,
            epochs=args.autoEncoder_epochs,
            view=view,
            device=device
        )
        torch.save(autoEncoder.state_dict(), f'{args.dataset}_autoEncoder_weights.pth')

    print(f'Ref View is {ref_view_idx}')

    try:
        init_X, init_labels, _ = next(iter(data_loader))
    except StopIteration:
        generator = torch.Generator().manual_seed(args.seed)
        temp_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            generator=generator,
            drop_last=True
        )
        init_X, init_labels, _ = next(iter(temp_loader))

    init_X = [x.to(device) for x in init_X]
    init_labels = [l.to(device).long() for l in init_labels]

    with torch.no_grad():
        init_Z, _ = autoEncoder(init_X)
        init_Z = [F.normalize(z, p=2, dim=1) for z in init_Z]
   
    _, all_prototypes_stacked = init_prototypes_with_spectral(
        init_Z=init_Z,
        class_num=class_num,
        affiliation_map=affiliation_map,
        device=device
    )

    model = Network(
        view_dims=dims,
        class_num=class_num,
        hyperedges_num=num_hyperedges,
        centres=all_prototypes_stacked,
        affiliation_map=affiliation_map,
        shared_embed_dim=args.shared_embed_dim,
        autoEncoder=autoEncoder
    ).to(device)
    autoEncoder.to(device)

    ae_params = model.autoEncoder.parameters()
    base_model_params = [
        param for name, param in model.named_parameters()
        if not name.startswith('autoEncoder.')
    ]
    optimizer_model = optim.Adam([
        {'params': base_model_params, 'lr': args.learning_rate, 'weight_decay': args.weight_decay},
        {'params': ae_params, 'lr': args.learning_rate / 10, 'weight_decay': args.weight_decay}
    ])

    train_main_model(
        model=model,
        data_loader=data_loader,
        optimizer=optimizer_model,
        epochs=args.epochs,
        args=args,
        view=view,
        ref_view_idx=ref_view_idx,
        device=device
    )

if __name__ == '__main__':
    main()

"""Training loop with early stopping."""
import copy

import torch
from tqdm import tqdm


def train_with_early_stopping(model, optimizer, loss_fn, train_loader, val_loader, epochs, patience, device,
                              min_epochs=0, select_on='loss', desc=None, position=None):
    if select_on not in ('loss', 'nll'):
        raise ValueError(f"select_on must be 'loss' or 'nll', got {select_on!r}")
    has_components = getattr(loss_fn, 'components', None) is not None
    if select_on == 'nll' and not has_components:
        raise ValueError("select_on='nll' requires a loss with components (last_nll)")
    best_value, best_state, best_epoch = float('inf'), None, None
    epochs_without_improvement = 0
    history = []

    def run_epoch(loader, train):
        total = total_nll = total_aux = 0.0
        for x, lengths, target_a, target_b, landmark in loader:
            x, landmark = x.to(device), landmark.to(device)
            target_a, target_b = target_a.to(device), target_b.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(x, lengths, landmark)
            loss = loss_fn(outputs, target_a, target_b)
            if train:
                loss.backward()
                optimizer.step()
            total += loss.item()
            if has_components:
                total_nll += loss_fn.last_nll
                total_aux += loss_fn.last_aux
        n = len(loader)
        return total / n, total_nll / n, total_aux / n

    bar = tqdm(range(epochs), desc=desc, position=position, leave=False, unit='epoch')
    for epoch in bar:
        model.train()
        train_loss, train_nll, train_aux = run_epoch(train_loader, train=True)
        model.eval()
        with torch.no_grad():
            val_loss, val_nll, val_aux = run_epoch(val_loader, train=False)

        row = dict(epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss)
        if has_components:
            row.update(train_nll=train_nll, val_nll=val_nll, train_aux=train_aux, val_aux=val_aux)
        if hasattr(loss_fn, 'history_extra'):
            row.update(loss_fn.history_extra())
        history.append(row)

        value = val_nll if select_on == 'nll' else val_loss
        if value < best_value:
            best_value, best_epoch = value, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        bar.set_postfix(train=f'{train_loss:.4f}', val=f'{val_loss:.4f}', best=f'{best_value:.4f}')
        if epochs_without_improvement >= patience and epoch + 1 >= min_epochs:
            break
    bar.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    for row in history:
        row['is_best'] = row['epoch'] == best_epoch
    return model, history

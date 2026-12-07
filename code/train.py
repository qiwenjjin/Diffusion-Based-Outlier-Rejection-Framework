import numpy as np
import torch
import torch.optim as optim
import sys
from tqdm import trange
import os
from test import valid
from loss import MatchLoss
from utils import tocuda
from tensorboardX import SummaryWriter

def train_step(step, optimizer, model, match_loss, data):
    if step >= 80000:
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr']*0.999996
    model.train()
    

    pred = model(data)
    diffuser_loss = pred["diffuser_loss"].mean()
    all_logits = pred["all_logits"]
    all_e_hat = pred["all_e_hat"]
    

    loss = 0
    loss_val = []
    for i in range(len(all_logits)):
        loss_i, geo_loss, cla_loss, l2_loss, _, _ = match_loss.run(step, data, all_logits[i], all_e_hat[i])
        loss += loss_i
        loss_val += [geo_loss, cla_loss, l2_loss]
    
    loss += diffuser_loss
    loss_val += [diffuser_loss.item()]
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    return loss_val


def train(model, train_loader, valid_loader, config):
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.parameters(), lr=config.train_lr, weight_decay = config.weight_decay)
    match_loss = MatchLoss(config)

    checkpoint_path = os.path.join(config.log_path, 'checkpoint.pth')
    config.resume = os.path.isfile(checkpoint_path)
    if config.resume:
        print('==> Resuming from checkpoint..')
        checkpoint = torch.load(checkpoint_path, map_location=device)
        best_acc = checkpoint['best_acc']
        start_epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        
    else:
        best_acc = -1
        start_epoch = 0
        
    train_loader_iter = iter(train_loader)
    writer=SummaryWriter(os.path.join(config.log_base,'log_file'))
    for step in trange(start_epoch, config.train_iter, ncols=config.tqdm_width):
        try:
            train_data = next(train_loader_iter)
        except StopIteration:
            train_loader_iter = iter(train_loader)
            train_data = next(train_loader_iter)
        train_data = tocuda(train_data, device=device)

        # run training
        cur_lr = optimizer.param_groups[0]['lr']
        loss_vals = train_step(step, optimizer, model, match_loss, train_data)
        writer.add_scalar('geo_loss',loss_vals[-4],step)
        writer.add_scalar('cla_loss',loss_vals[-3],step)
        writer.add_scalar('l2_loss',loss_vals[-2],step)
        writer.add_scalar('diffusion_loss',loss_vals[-1],step)

        # Check if we want to write validation
        b_save = ((step + 1) % config.save_intv) == 0
        b_validate = ((step + 1) % config.val_intv) == 0
        if b_validate:
            va_res, _, _, _,  _, _, _  = valid(valid_loader, model, step, config)
            writer.add_scalar('AUC5',va_res[0],step)
            writer.add_scalar('AUC10',va_res[1],step)
            writer.add_scalar('AUC20',va_res[2],step)
            
            if va_res[0] > best_acc:
                print('AUC@5\t AUC@10\t AUC@20\t')
                print('{:.2f}\t {:.2f}\t {:.2f}\t'.format(va_res[0]*100, va_res[1]*100, va_res[2]*100))
                best_acc = va_res[0]
                torch.save({
                'epoch': step + 1,
                'state_dict': model.state_dict(),
                'best_acc': best_acc,
                'optimizer' : optimizer.state_dict(),
                }, os.path.join(config.log_path, 'model_best.pth'))
        if b_save:
            torch.save({
            'epoch': step + 1,
            'state_dict': model.state_dict(),
            'best_acc': best_acc,
            'optimizer' : optimizer.state_dict(),
            }, checkpoint_path)

    writer.close()

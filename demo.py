"""Démonstration des briques PyTorch sur une droite puis deux nuages 2D."""
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fit(model, features, targets, criterion, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=.03)
    batches = DataLoader(TensorDataset(features, targets), batch_size=32, shuffle=True)
    model.train()
    for _ in range(epochs):
        for x,y in batches:
            opt.zero_grad()
            loss = criterion(model(x),y)
            loss.backward()
            opt.step()
    model.eval()


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    matrix = torch.arange(6,dtype=torch.float32).reshape(2,3)
    print('Forme, transposée, produit matriciel',matrix.shape,matrix.T,matrix @ matrix.T)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.linspace(-2,2,200).unsqueeze(1).to(device)
    y = 3*x + 2 + .2*torch.randn_like(x)
    order = torch.randperm(len(x),device=device)
    line_train,line_test = order[:160],order[160:]
    line = nn.Linear(1,1).to(device)
    fit(line,x[line_train],y[line_train],nn.MSELoss(),80)
    with torch.inference_mode():
        rmse = (line(x[line_test])-y[line_test]).square().mean().sqrt().item()
        print(f'Droite apprise : y = {line.weight.item():.3f}x + {line.bias.item():.3f}, RMSE {rmse:.3f}')
    xy = torch.cat([torch.randn(160,2)-1,torch.randn(160,2)+1]).to(device)
    labels = torch.arange(2,device=device).repeat_interleave(160)
    order = torch.randperm(len(xy),device=device)
    tr,te = order[:256],order[256:]
    def classifier():
        return nn.Sequential(nn.Linear(2,12),nn.ReLU(),nn.Linear(12,2)).to(device)
    model = classifier()
    fit(model,xy[tr],labels[tr],nn.CrossEntropyLoss(),40)
    out = Path('data/demo')
    out.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out/'nuages.pth')
    reloaded = classifier().eval()
    reloaded.load_state_dict(torch.load(out/'nuages.pth',map_location=device,weights_only=True))
    with torch.inference_mode():
        torch.testing.assert_close(model(xy[te]),reloaded(xy[te]))
        pred = reloaded(xy[te]).argmax(1)
        cm = torch.bincount(2*labels[te]+pred,minlength=4).reshape(2,2)
        print('Matrice de confusion sur le test',cm.cpu().tolist())
        print('Exactitude', (pred==labels[te]).float().mean().item())
        grid = torch.linspace(-4,4,121,device=device)
        gx,gy = torch.meshgrid(grid,grid,indexing='xy')
        classes = reloaded(torch.stack((gx,gy),-1)).argmax(-1)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        axes[0].scatter(x[line_test].cpu(),y[line_test].cpu(),s=8)
        axes[0].plot(x.cpu(),line(x).cpu(),color='black')
        axes[0].set_title('Régression et points de test')
        axes[1].contourf(gx.cpu(),gy.cpu(),classes.cpu(),alpha=.25)
        axes[1].scatter(*xy[te].T.cpu(),c=labels[te].cpu(),s=12)
        axes[1].set_title('Frontière et classes du test')
        fig.tight_layout()
        fig.savefig(out/'predictions.png')
    print('Figure et poids enregistrés dans',out)


if __name__=='__main__':
    main()
